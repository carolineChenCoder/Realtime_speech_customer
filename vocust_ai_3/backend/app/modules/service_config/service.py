from copy import deepcopy
from io import BytesIO
from pathlib import Path
import re
import threading
from typing import TypeVar, cast

from fastapi import HTTPException, status
from openpyxl import load_workbook

from app.schemas.service_config import (
    IndustryPresetApplyRequest,
    IndustryPresetApplyResponse,
    IndustryPresetIntentRead,
    IndustryPresetRead,
    IndustryPresetSlotRead,
    IntentSlotBindingCreate,
    IntentSlotBindingListResponse,
    IntentSlotBindingRead,
    IntentSlotBindingRecord,
    IntentSlotBindingUpdate,
    ItemCatalogCreate,
    ItemCatalogImportError,
    ItemCatalogImportResponse,
    ItemCatalogListResponse,
    ItemCatalogRead,
    ItemCatalogRecord,
    ItemCatalogTemplateApplyResponse,
    ItemCatalogTemplateItem,
    ItemCatalogTemplateRead,
    ItemCatalogUpdate,
    ServiceIntentCreate,
    ServiceIntentListResponse,
    ServiceIntentRead,
    ServiceIntentRecord,
    ServiceIntentUpdate,
    SlotDefinitionCreate,
    SlotDefinitionListResponse,
    SlotDefinitionRead,
    SlotDefinitionRecord,
    SlotDefinitionUpdate,
    RetrievalStrategyConfigRead,
    RetrievalStrategyConfigUpdate,
    build_intent_slot_binding_record,
    build_item_catalog_record,
    build_service_intent_record,
    build_slot_definition_record,
)
from app.storage.state_store import get_state_store, model_dump_jsonable

_service_intent_store: dict[str, list[ServiceIntentRecord]] = {
    "demo-hotel": [
        ServiceIntentRecord(
            id="service-intent-demo-001",
            hotel_code="demo-hotel",
            intent_code="deliver_items",
            intent_name="送物",
            description="为住中客人配送水、拖鞋、毛巾、充电线等物品。",
            example_utterances=["给我送两瓶水", "帮我拿一双拖鞋和充电线"],
            priority=20,
            confirmation_template="好的，已为您记录 {summary}，请确认是否这样安排？",
            completion_template="好的，已安排{summary}，请稍候。",
            more_help_template="请问还有其他需要帮助的吗？",
            cancel_template="好的，本次送物需求已取消。",
            is_enabled=True,
        ),
        ServiceIntentRecord(
            id="service-intent-demo-002",
            hotel_code="demo-hotel",
            intent_code="repair",
            intent_name="维修",
            description="处理空调、电视、灯光等设备维修诉求。",
            example_utterances=["空调不制冷", "电视打不开了快来看看"],
            priority=30,
            confirmation_template="好的，已为您记录 {summary}，请确认是否报修。",
            completion_template="好的，维修需求已为您登记，工程部会尽快处理。",
            more_help_template="请问还需要我继续帮您处理其他事情吗？",
            cancel_template="好的，本次维修需求已取消。",
            is_enabled=True,
        ),
        ServiceIntentRecord(
            id="service-intent-demo-003",
            hotel_code="demo-hotel",
            intent_code="cleaning",
            intent_name="打扫清洁",
            description="处理客人打扫房间、更换床品、清洁卫生间等清洁服务诉求。",
            example_utterances=["帮我打扫一下房间", "清理一下马桶", "换一下床单", "卫生间需要清洁"],
            priority=25,
            confirmation_template="好的，已为您记录 {summary}，请确认是否安排清洁服务？",
            completion_template="好的，清洁服务已为您登记，客房部会尽快安排。",
            more_help_template="请问还需要我继续帮您处理其他事情吗？",
            cancel_template="好的，本次清洁服务需求已取消。",
            is_enabled=True,
        ),
    ]
}

_slot_definition_store: dict[str, list[SlotDefinitionRecord]] = {
    "demo-hotel": [
        SlotDefinitionRecord(
            id="slot-demo-001",
            hotel_code="demo-hotel",
            slot_key="item_name",
            slot_name="物品名称",
            slot_type="text",
            is_multi_value=True,
            default_value=None,
            enum_options=[],
            allow_llm_guess=False,
            validation_rules=["must_exist_in_item_catalog"],
            follow_up_prompt="请问您需要什么物品？",
            clarify_prompt="请问您说的是哪种物品？",
            confirm_label="物品",
            is_enabled=True,
        ),
        SlotDefinitionRecord(
            id="slot-demo-002",
            hotel_code="demo-hotel",
            slot_key="quantity",
            slot_name="数量",
            slot_type="number",
            is_multi_value=False,
            default_value="1",
            enum_options=[],
            allow_llm_guess=True,
            validation_rules=["positive_integer"],
            follow_up_prompt="请问您需要几份？",
            clarify_prompt="请确认一下具体数量。",
            confirm_label="数量",
            is_enabled=True,
        ),
        SlotDefinitionRecord(
            id="slot-demo-003",
            hotel_code="demo-hotel",
            slot_key="delivery_time",
            slot_name="配送时间",
            slot_type="datetime",
            is_multi_value=False,
            default_value=None,
            enum_options=[],
            allow_llm_guess=True,
            validation_rules=[],
            follow_up_prompt="请问您希望什么时候送达？",
            clarify_prompt="请再确认一下送达时间。",
            confirm_label="配送时间",
            is_enabled=True,
        ),
        SlotDefinitionRecord(
            id="slot-demo-004",
            hotel_code="demo-hotel",
            slot_key="placement_location",
            slot_name="放置位置",
            slot_type="location_text",
            is_multi_value=False,
            default_value=None,
            enum_options=[],
            allow_llm_guess=True,
            validation_rules=[],
            follow_up_prompt="请问送到后放在哪里？",
            clarify_prompt="请再确认一下放置位置。",
            confirm_label="放置位置",
            is_enabled=True,
        ),
        SlotDefinitionRecord(
            id="slot-demo-005",
            hotel_code="demo-hotel",
            slot_key="delivery_method",
            slot_name="配送方式",
            slot_type="single_select",
            is_multi_value=False,
            default_value="人工",
            enum_options=["人工", "机器人"],
            allow_llm_guess=True,
            validation_rules=["must_be_in_enum"],
            follow_up_prompt="请问希望人工送达还是机器人送达？",
            clarify_prompt="请在人工送达和机器人送达中选择一种。",
            confirm_label="配送方式",
            is_enabled=True,
        ),
        SlotDefinitionRecord(
            id="slot-demo-006",
            hotel_code="demo-hotel",
            slot_key="device_name",
            slot_name="设备名称",
            slot_type="text",
            is_multi_value=False,
            default_value=None,
            enum_options=[],
            allow_llm_guess=True,
            validation_rules=[],
            follow_up_prompt="请问具体是哪一个设备需要维修？",
            clarify_prompt="请再描述一下具体设备名称。",
            confirm_label="设备",
            is_enabled=True,
        ),
        SlotDefinitionRecord(
            id="slot-demo-007",
            hotel_code="demo-hotel",
            slot_key="issue_description",
            slot_name="故障现象",
            slot_type="text",
            is_multi_value=False,
            default_value=None,
            enum_options=[],
            allow_llm_guess=True,
            validation_rules=[],
            follow_up_prompt="请问出现了什么故障现象？",
            clarify_prompt="请再说明一下故障现象。",
            confirm_label="故障现象",
            is_enabled=True,
        ),
        SlotDefinitionRecord(
            id="slot-demo-008",
            hotel_code="demo-hotel",
            slot_key="allow_entry",
            slot_name="允许进房",
            slot_type="boolean",
            is_multi_value=False,
            default_value=None,
            enum_options=["是", "否"],
            allow_llm_guess=False,
            validation_rules=["must_be_explicit_yes_or_no"],
            follow_up_prompt="如果您不在房间，是否允许工程师刷卡进房维修？",
            clarify_prompt="请明确告诉我是否允许工程师进房维修。",
            confirm_label="允许进房",
            is_enabled=True,
        ),
    ]
}

_intent_slot_binding_store: dict[str, list[IntentSlotBindingRecord]] = {
    "demo-hotel": [
        IntentSlotBindingRecord(
            id="binding-demo-001",
            hotel_code="demo-hotel",
            service_intent_id="service-intent-demo-001",
            slot_id="slot-demo-001",
            display_order=1,
            is_required=True,
            override_default_value=None,
            override_follow_up_prompt=None,
            override_clarify_prompt=None,
            override_validation_rules=[],
            is_enabled=True,
        ),
        IntentSlotBindingRecord(
            id="binding-demo-002",
            hotel_code="demo-hotel",
            service_intent_id="service-intent-demo-001",
            slot_id="slot-demo-002",
            display_order=2,
            is_required=True,
            override_default_value="1",
            override_follow_up_prompt=None,
            override_clarify_prompt=None,
            override_validation_rules=[],
            is_enabled=True,
        ),
        IntentSlotBindingRecord(
            id="binding-demo-003",
            hotel_code="demo-hotel",
            service_intent_id="service-intent-demo-001",
            slot_id="slot-demo-005",
            display_order=3,
            is_required=False,
            override_default_value="人工",
            override_follow_up_prompt=None,
            override_clarify_prompt=None,
            override_validation_rules=[],
            is_enabled=True,
        ),
        IntentSlotBindingRecord(
            id="binding-demo-004",
            hotel_code="demo-hotel",
            service_intent_id="service-intent-demo-002",
            slot_id="slot-demo-006",
            display_order=1,
            is_required=True,
            override_default_value=None,
            override_follow_up_prompt=None,
            override_clarify_prompt=None,
            override_validation_rules=[],
            is_enabled=True,
        ),
        IntentSlotBindingRecord(
            id="binding-demo-005",
            hotel_code="demo-hotel",
            service_intent_id="service-intent-demo-002",
            slot_id="slot-demo-007",
            display_order=2,
            is_required=True,
            override_default_value=None,
            override_follow_up_prompt=None,
            override_clarify_prompt=None,
            override_validation_rules=[],
            is_enabled=True,
        ),
        IntentSlotBindingRecord(
            id="binding-demo-006",
            hotel_code="demo-hotel",
            service_intent_id="service-intent-demo-002",
            slot_id="slot-demo-008",
            display_order=3,
            is_required=True,
            override_default_value=None,
            override_follow_up_prompt="如果您不在房间，是否允许工程师刷卡进房维修？",
            override_clarify_prompt=None,
            override_validation_rules=[],
            is_enabled=True,
        ),
    ]
}

_item_catalog_store: dict[str, list[ItemCatalogRecord]] = {
    "demo-hotel": [
        ItemCatalogRecord(
            id="item-demo-001",
            hotel_code="demo-hotel",
            item_name="矿泉水",
            aliases=["水", "瓶装水"],
            guide_script="好的，请问需要几瓶矿泉水？",
            guide_trigger_mode="missing_quantity",
            option_values=[],
            option_prompt=None,
            default_quantity=2,
            max_quantity=6,
            over_limit_script="抱歉，矿泉水单次最多可送 6 瓶。",
            out_of_stock_script="抱歉，当前矿泉水暂时缺货，我可以帮您换成其他饮用水。",
            is_enabled=True,
        ),
        ItemCatalogRecord(
            id="item-demo-002",
            hotel_code="demo-hotel",
            item_name="拖鞋",
            aliases=["一次性拖鞋", "鞋"],
            guide_script="好的，请问需要几双拖鞋？",
            guide_trigger_mode="missing_quantity",
            option_values=[],
            option_prompt=None,
            default_quantity=2,
            max_quantity=4,
            over_limit_script="抱歉，拖鞋单次最多可送 4 双。",
            out_of_stock_script="抱歉，当前拖鞋库存不足，我可以帮您联系人工处理。",
            is_enabled=True,
        ),
        ItemCatalogRecord(
            id="item-demo-004",
            hotel_code="demo-hotel",
            item_name="毛巾",
            aliases=["浴巾", "大毛巾", "小毛巾"],
            guide_script="好的，请问需要几条毛巾？",
            guide_trigger_mode="missing_quantity",
            option_values=[],
            option_prompt=None,
            default_quantity=1,
            max_quantity=6,
            over_limit_script="抱歉，毛巾单次最多可送 6 条。",
            out_of_stock_script="抱歉，当前毛巾暂时缺货，我可以帮您联系人工处理。",
            is_enabled=True,
        ),
        ItemCatalogRecord(
            id="item-demo-003",
            hotel_code="demo-hotel",
            item_name="充电线",
            aliases=["数据线", "充电器线"],
            guide_script="好的，请问需要苹果接口还是安卓接口的充电线？",
            guide_trigger_mode="missing_quantity",
            option_values=["苹果接口", "安卓接口"],
            option_prompt="我们有{options}，请问您要哪一种？",
            default_quantity=1,
            max_quantity=1,
            over_limit_script="抱歉，充电线单次仅可借用 1 根。",
            out_of_stock_script="抱歉，当前充电线暂时借完了，我可以帮您联系前台处理。",
            is_enabled=True,
        ),
    ]
}

SUPPORTED_ITEM_CATALOG_EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}
DEFAULT_ITEM_TEMPLATE_CODE = "hotel-items-default"
DEFAULT_ITEM_TEMPLATE_NAME = "酒店物品清单模板"
DEFAULT_ITEM_TEMPLATE_FILENAME = "物品清单.xlsx"

ITEM_CATALOG_IMPORT_HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "item_name": ("词典值", "物品名称", "名称", "item_name"),
    "max_quantity": ("最大值", "最大数量", "max_quantity"),
    "option_values": ("可选值", "选项", "option_values"),
    "default_quantity": ("默认值", "默认数量", "default_quantity"),
    "out_of_stock_script": ("物品缺失回复", "缺货话术", "out_of_stock_script"),
    "aliases": ("别称", "别名", "同义词", "aliases"),
    "guide_script": ("引导话术", "guide_script"),
    "option_prompt": ("可选值话术", "option_prompt"),
    "over_limit_script": ("超量话术", "over_limit_script"),
    "is_enabled": ("启用", "是否启用", "is_enabled"),
}


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", value).strip().casefold()


def _find_item_catalog_template_source_file() -> Path:
    repo_root = Path(__file__).resolve().parents[4]
    candidates = (
        repo_root / DEFAULT_ITEM_TEMPLATE_FILENAME,
        repo_root / "backend" / DEFAULT_ITEM_TEMPLATE_FILENAME,
    )

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Item catalog template file not found: {DEFAULT_ITEM_TEMPLATE_FILENAME}",
    )


def _excel_cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value)
    return str(value).strip()


def _parse_delimited_values(value: str) -> list[str]:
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


def _parse_enabled(value: str, *, default: bool = True) -> bool:
    normalized = value.strip().casefold()
    if not normalized:
        return default
    if normalized in {"1", "true", "yes", "y", "是", "启用", "开启"}:
        return True
    if normalized in {"0", "false", "no", "n", "否", "停用", "关闭"}:
        return False
    return default


def _resolve_item_import_headers(header_row: tuple[object, ...]) -> dict[str, int]:
    index_by_header: dict[str, int] = {}
    for index, header in enumerate(header_row):
        normalized_header = _normalize_text(_excel_cell_text(header))
        if not normalized_header:
            continue
        index_by_header[normalized_header] = index

    result: dict[str, int] = {}
    for field_name, aliases in ITEM_CATALOG_IMPORT_HEADER_ALIASES.items():
        for alias in aliases:
            found_index = index_by_header.get(_normalize_text(alias))
            if found_index is not None:
                result[field_name] = found_index
                break
    return result


def _build_item_catalog_payload_from_excel_row(
    row: tuple[object, ...],
    *,
    row_number: int,
    header_map: dict[str, int],
) -> tuple[ItemCatalogCreate | None, list[str]]:
    def read_value(field_name: str) -> str:
        index = header_map.get(field_name)
        if index is None:
            return ""
        if index >= len(row):
            return ""
        return _excel_cell_text(row[index]).strip()

    errors: list[str] = []

    item_name = read_value("item_name")
    if not item_name:
        errors.append("“词典值/物品名称”不能为空")

    default_quantity_raw = read_value("default_quantity")
    default_quantity = 1
    if default_quantity_raw:
        try:
            default_quantity = int(float(default_quantity_raw))
        except ValueError:
            errors.append("“默认值”必须是正整数")
        else:
            if default_quantity < 1:
                errors.append("“默认值”必须大于等于 1")

    max_quantity_raw = read_value("max_quantity")
    max_quantity = max(default_quantity, 1)
    if max_quantity_raw:
        try:
            max_quantity = int(float(max_quantity_raw))
        except ValueError:
            errors.append("“最大值”必须是正整数")
        else:
            if max_quantity < 1:
                errors.append("“最大值”必须大于等于 1")
            if max_quantity < default_quantity:
                errors.append("“最大值”不能小于“默认值”")

    aliases = _parse_delimited_values(read_value("aliases"))
    option_values = _parse_delimited_values(read_value("option_values"))
    guide_script = read_value("guide_script") or None

    option_prompt = read_value("option_prompt") or None
    if option_values and not option_prompt:
        option_prompt = "我们有{options}，请问您要哪一种？"
    if not option_values:
        option_prompt = None

    over_limit_script = read_value("over_limit_script")
    if not over_limit_script and item_name:
        over_limit_script = f"抱歉，{item_name}单次最多可送 {max_quantity} 份。"

    out_of_stock_script = read_value("out_of_stock_script")
    if not out_of_stock_script and item_name:
        out_of_stock_script = f"抱歉，当前{item_name}暂时缺货，我可以帮您联系人工处理。"

    is_enabled = _parse_enabled(read_value("is_enabled"), default=True)

    if errors:
        return None, errors

    return (
        ItemCatalogCreate(
            item_name=item_name,
            aliases=aliases,
            guide_script=guide_script,
            option_values=option_values,
            option_prompt=option_prompt,
            default_quantity=default_quantity,
            max_quantity=max_quantity,
            over_limit_script=over_limit_script,
            out_of_stock_script=out_of_stock_script,
            is_enabled=is_enabled,
        ),
        [],
    )


def _parse_item_catalog_excel_content(
    content: bytes,
) -> tuple[int, list[tuple[int, ItemCatalogCreate]], list[ItemCatalogImportError]]:
    try:
        workbook = load_workbook(filename=BytesIO(content), data_only=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"无法解析 Excel 文件，请检查格式是否正确：{exc}",
        ) from exc

    worksheet = workbook.worksheets[0] if workbook.worksheets else None
    if worksheet is None:
        return 0, [], []

    rows = list(worksheet.iter_rows(values_only=True))
    if not rows:
        return 0, [], []

    header_map = _resolve_item_import_headers(rows[0])
    if "item_name" not in header_map:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="缺少必填列：词典值（或物品名称）。",
        )

    payload_rows: list[tuple[int, ItemCatalogCreate]] = []
    errors: list[ItemCatalogImportError] = []
    total_rows = 0

    for row_number, row in enumerate(rows[1:], start=2):
        if not any(_excel_cell_text(cell) for cell in row):
            continue

        total_rows += 1
        payload, row_errors = _build_item_catalog_payload_from_excel_row(
            row,
            row_number=row_number,
            header_map=header_map,
        )
        if row_errors:
            errors.append(
                ItemCatalogImportError(
                    row_number=row_number,
                    message="；".join(row_errors),
                )
            )
            continue
        if payload is not None:
            payload_rows.append((row_number, payload))

    return total_rows, payload_rows, errors


def _find_item_catalog_index_by_name(hotel_code: str, item_name: str) -> int | None:
    normalized_name = _normalize_text(item_name)
    if not normalized_name:
        return None

    items = _item_catalog_store.setdefault(hotel_code, [])
    for index, item in enumerate(items):
        if _normalize_text(item.item_name) == normalized_name:
            return index
    return None


def _resolve_item_catalog_template(template_code: str) -> ItemCatalogTemplateRead:
    normalized_code = template_code.strip().lower()
    if normalized_code != DEFAULT_ITEM_TEMPLATE_CODE:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Item catalog template not found.",
        )

    source_file = _find_item_catalog_template_source_file()
    content = source_file.read_bytes()
    _, payload_rows, _ = _parse_item_catalog_excel_content(content)

    deduped: list[ItemCatalogTemplateItem] = []
    seen_item_names: set[str] = set()
    for _, payload in payload_rows:
        key = _normalize_text(payload.item_name)
        if not key or key in seen_item_names:
            continue
        seen_item_names.add(key)
        deduped.append(ItemCatalogTemplateItem(**payload.model_dump()))

    return ItemCatalogTemplateRead(
        template_code=DEFAULT_ITEM_TEMPLATE_CODE,
        template_name=DEFAULT_ITEM_TEMPLATE_NAME,
        source_file=str(source_file),
        items=deduped,
        total=len(deduped),
    )

DEFAULT_RETRIEVAL_OBJECT_ALIAS_GROUPS: dict[str, list[str]] = {
    "wifi": ["wifi", "wi-fi", "无线网", "无线网络", "网络", "wlan"],
    "in_room_refreshment": [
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
    ],
    "parking": ["停车", "停车场", "泊车", "车位"],
    "breakfast": ["早餐", "早饭", "早茶"],
    "laundry": ["洗衣", "洗衣房", "洗衣服务", "洗衣单"],
    "swimming_pool": ["泳池", "游泳池", "室内泳池", "恒温泳池", "泳馆"],
    "luggage": ["寄存", "寄放", "行李", "行李寄存"],
    "umbrella": ["雨伞", "借伞", "伞"],
    "spa_wellness": [
        "spa",
        "spa养生馆",
        "spa馆",
        "水疗",
        "水疗中心",
        "养生馆",
        "养生中心",
        "康体中心",
    ],
    "gym_fitness": ["健身房", "健身室", "健身中心", "健身", "fitness", "gym"],
    "chess_room": ["棋牌室", "棋牌", "麻将", "麻将房", "桌游室"],
    "food_heating": ["食品加热", "加热服务", "热饭", "热菜", "微波炉"],
    "smoking_area": ["吸烟区", "抽烟区", "吸烟", "抽烟", "禁烟", "无烟"],
    "ev_charging": ["充电桩", "充电车位", "电车充电", "新能源充电"],
}
DEFAULT_RETRIEVAL_OBJECT_GROUP_LABELS: dict[str, str] = {
    "wifi": "客房Wi-Fi",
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
DEFAULT_RETRIEVAL_QUERY_EXPANSION_TEMPLATES: dict[str, dict[str, list[str]]] = {
    "wifi": {
        "general": ["房间wifi怎么连", "客房无线网连接方式"],
        "password": ["wifi密码是多少", "无线网密码是多少"],
        "contact": ["网络异常联系前台电话"],
    },
    "in_room_refreshment": {
        "price": [
            "房间里的水和小吃是否免费",
            "客房迷你吧饮品是否收费",
            "客房饮品和小吃是否收费",
        ],
        "general": ["客房饮品和小吃政策"],
    },
    "parking": {
        "price": ["停车场怎么收费", "停车是否免费"],
        "general": ["停车场规则"],
    },
    "breakfast": {
        "time": ["早餐几点开始", "早餐供应时间"],
        "location": ["早餐厅在几楼", "早餐在哪里"],
        "price": ["早餐是否免费"],
    },
    "laundry": {
        "price": ["洗衣服务是否收费"],
        "general": ["洗衣服务说明"],
    },
    "swimming_pool": {
        "time": ["泳池开放时间", "游泳池几点开放", "泳池营业时间"],
        "location": ["泳池在哪里", "游泳池在几楼"],
        "price": ["泳池是否免费", "游泳池是否收费"],
        "general": ["酒店是否有泳池", "游泳池使用规则"],
    },
    "spa_wellness": {
        "time": ["SPA营业时间", "SPA几点开放", "水疗中心开放时间"],
        "location": ["SPA在哪里", "SPA养生馆在几楼", "水疗中心在哪里"],
        "price": ["SPA是否收费", "SPA多少钱", "水疗是否收费"],
        "general": ["酒店有SPA吗", "酒店有水疗吗", "酒店有养生馆吗"],
    },
    "gym_fitness": {
        "time": ["健身房营业时间", "健身房几点开放"],
        "location": ["健身房在哪里", "健身房在几楼"],
        "price": ["健身房是否收费"],
        "general": ["酒店有健身房吗"],
    },
    "chess_room": {
        "time": ["棋牌室营业时间", "棋牌室几点开放"],
        "location": ["棋牌室在哪里", "棋牌室在几楼"],
        "price": ["棋牌室收费吗", "棋牌室怎么收费"],
        "general": ["酒店有棋牌室吗"],
    },
    "food_heating": {
        "general": ["酒店可以加热食物吗", "酒店有食品加热服务吗"],
        "location": ["食品加热在哪里处理"],
    },
    "smoking_area": {
        "general": ["酒店可以吸烟吗", "酒店有吸烟区吗", "酒店禁烟吗"],
        "location": ["吸烟区在哪里"],
    },
    "ev_charging": {
        "general": ["酒店有充电桩吗"],
        "location": ["充电桩在哪里"],
        "price": ["充电桩怎么收费", "电车充电是否收费"],
    },
}
DEFAULT_EXISTENCE_QUERY_MARKERS: list[str] = [
    "有吗",
    "有没有",
    "有无",
    "是否有",
    "是否提供",
    "提供吗",
    "能用吗",
    "可以用吗",
]
DEFAULT_EXISTENCE_NEGATIVE_PREFIXES: list[str] = [
    "没有",
    "无",
    "不提供",
    "未提供",
    "不设",
    "未设",
    "暂无",
    "不支持",
]
DEFAULT_EXISTENCE_POSITIVE_PREFIXES: list[str] = [
    "有",
    "设有",
    "提供",
    "开放",
    "可用",
    "可使用",
    "可以使用",
    "能使用",
]
DEFAULT_EXISTENCE_POSITIVE_HINTS: list[str] = [
    "开放时间",
    "营业时间",
    "可前往",
    "可使用",
    "可以使用",
    "才能使用",
]
DEFAULT_SERVICE_SLOT_FOLLOW_UP_TEMPLATES: dict[str, list[str]] = {
    "deliver_items.delivery_time": [
        "好的，想确认一下，您希望大概几点送到呢？",
        "收到，请问您希望什么时间送达？",
    ],
    "deliver_items.placement_location": [
        "好的，请问送到后放在房间哪里更方便？",
        "没问题，想确认一下放置位置（例如门口、桌上）。",
    ],
    "repair.allow_entry": [
        "为了尽快处理，请问如果您不在房间，是否允许工程师刷卡进房维修？",
    ],
    "delivery_time": [
        "请问您希望什么时候安排呢？",
    ],
    "placement_location": [
        "请问希望放在哪里呢？",
    ],
}
DEFAULT_SERVICE_SLOT_CLARIFY_TEMPLATES: dict[str, list[str]] = {
    "deliver_items.delivery_time": [
        "抱歉，我还没完全听清送达时间，方便再说一次吗？",
    ],
    "deliver_items.placement_location": [
        "抱歉，我还没听清放置位置，麻烦再说一下具体位置。",
    ],
    "repair.allow_entry": [
        "为了确认安排，请明确告诉我是否允许工程师进房维修（是/否）。",
    ],
}

HOTEL_INDUSTRY_PRESET_SLOT_TEMPLATES: dict[str, dict[str, object]] = {
    "room_number": {
        "slot_name": "服务房号",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": False,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我需要服务的房号。",
        "clarify_prompt": "抱歉没听清房号，麻烦再说一次。",
        "confirm_label": "服务房号",
    },
    "target_room_number": {
        "slot_name": "目标房号",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": False,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我要服务的目标房号。",
        "clarify_prompt": "抱歉没听清目标房号，麻烦再说一次。",
        "confirm_label": "目标房号",
    },
    "request_time": {
        "slot_name": "服务时间",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您希望什么时间安排？",
        "clarify_prompt": "请再确认一下具体服务时间。",
        "confirm_label": "服务时间",
    },
    "wakeup_time": {
        "slot_name": "叫醒时间",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您希望几点叫醒？",
        "clarify_prompt": "请再确认一下叫醒时间。",
        "confirm_label": "叫醒时间",
    },
    "order_items": {
        "slot_name": "餐品信息",
        "slot_type": "text",
        "is_multi_value": True,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我需要点哪些餐品。",
        "clarify_prompt": "抱歉，我还没听清餐品内容，麻烦再说一次。",
        "confirm_label": "餐品",
    },
    "delivery_time": {
        "slot_name": "送达时间",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您希望什么时候送达？",
        "clarify_prompt": "请再确认一下送达时间。",
        "confirm_label": "送达时间",
    },
    "placement_location": {
        "slot_name": "放置位置",
        "slot_type": "location_text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问送到后放在哪里？",
        "clarify_prompt": "请再确认一下放置位置。",
        "confirm_label": "放置位置",
    },
    "contact_phone": {
        "slot_name": "联系电话",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": False,
        "validation_rules": [],
        "follow_up_prompt": "请留下一个便于联系的手机号。",
        "clarify_prompt": "抱歉没听清联系电话，麻烦再说一次。",
        "confirm_label": "联系电话",
    },
    "service_target": {
        "slot_name": "服务对象",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请说明需要催促的服务事项。",
        "clarify_prompt": "抱歉，我还没听清要催促的服务事项。",
        "confirm_label": "服务对象",
    },
    "item_name": {
        "slot_name": "物品名称",
        "slot_type": "text",
        "is_multi_value": True,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["must_exist_in_item_catalog"],
        "follow_up_prompt": "请问您需要什么物品？",
        "clarify_prompt": "请再确认一下具体物品。",
        "confirm_label": "物品",
    },
    "quantity": {
        "slot_name": "数量",
        "slot_type": "number",
        "is_multi_value": False,
        "default_value": "1",
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["positive_integer"],
        "follow_up_prompt": "请问需要几份？",
        "clarify_prompt": "请再确认一下具体数量。",
        "confirm_label": "数量",
    },
    "device_name": {
        "slot_name": "设备名称",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问是哪个设备需要处理？",
        "clarify_prompt": "请再说明一下具体设备。",
        "confirm_label": "设备",
    },
    "issue_description": {
        "slot_name": "问题描述",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请描述一下具体问题。",
        "clarify_prompt": "抱歉没听清问题描述，请再说一次。",
        "confirm_label": "问题描述",
    },
    "allow_entry": {
        "slot_name": "允许进房",
        "slot_type": "boolean",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": ["是", "否"],
        "allow_llm_guess": False,
        "validation_rules": ["must_be_explicit_yes_or_no"],
        "follow_up_prompt": "如果您不在房间，是否允许工作人员进房处理？",
        "clarify_prompt": "请明确告诉我是否允许工作人员进房处理（是/否）。",
        "confirm_label": "允许进房",
    },
    "change_type": {
        "slot_name": "变更类型",
        "slot_type": "single_select",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": ["换房", "升级房型"],
        "allow_llm_guess": True,
        "validation_rules": ["must_be_in_enum"],
        "follow_up_prompt": "请问您是希望换房，还是升级房型？",
        "clarify_prompt": "请在“换房”与“升级房型”中选择一个。",
        "confirm_label": "变更类型",
    },
    "desired_room_type": {
        "slot_name": "目标房型",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您希望的房型是？",
        "clarify_prompt": "抱歉没听清目标房型，请再说一次。",
        "confirm_label": "目标房型",
    },
    "reason": {
        "slot_name": "原因说明",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请简单说明一下原因，方便我们加急处理。",
        "clarify_prompt": "抱歉没听清原因说明，请再说一次。",
        "confirm_label": "原因说明",
    },
    "cancel_target": {
        "slot_name": "撤销对象",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我要撤销哪一项服务。",
        "clarify_prompt": "抱歉没听清要撤销的服务，请再说一次。",
        "confirm_label": "撤销对象",
    },
    "extended_checkout_time": {
        "slot_name": "延迟退房时间",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您希望延迟到几点退房？",
        "clarify_prompt": "请再确认一下延迟退房时间。",
        "confirm_label": "延迟退房时间",
    },
    "complaint_type": {
        "slot_name": "投诉类型",
        "slot_type": "single_select",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": ["服务态度", "卫生", "设施", "噪音", "其他"],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问是关于哪一类问题的投诉？",
        "clarify_prompt": "请再确认一下投诉类型。",
        "confirm_label": "投诉类型",
    },
    "complaint_detail": {
        "slot_name": "投诉详情",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请您描述一下具体情况。",
        "clarify_prompt": "抱歉没听清投诉详情，请再说一次。",
        "confirm_label": "投诉详情",
    },
    "expected_resolution": {
        "slot_name": "期望处理方式",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您期望我们如何处理？",
        "clarify_prompt": "请再确认一下期望处理方式。",
        "confirm_label": "期望处理方式",
    },
    "card_count": {
        "slot_name": "房卡数量",
        "slot_type": "number",
        "is_multi_value": False,
        "default_value": "1",
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["positive_integer"],
        "follow_up_prompt": "请问需要配送几张房卡？",
        "clarify_prompt": "请再确认一下房卡数量。",
        "confirm_label": "房卡数量",
    },
    "laundry_service_mode": {
        "slot_name": "洗衣服务类型",
        "slot_type": "single_select",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": ["送洗", "自助洗衣房"],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您是需要送洗服务，还是使用自助洗衣房？",
        "clarify_prompt": "请在“送洗服务”和“自助洗衣房”中选择一个。",
        "confirm_label": "洗衣服务类型",
    },
    "dryer_service_mode": {
        "slot_name": "烘干服务类型",
        "slot_type": "single_select",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": ["送洗烘干", "自助烘干"],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您是需要送洗烘干，还是使用自助烘干？",
        "clarify_prompt": "请在“送洗烘干”和“自助烘干”中选择一个。",
        "confirm_label": "烘干服务类型",
    },
    "service_type": {
        "slot_name": "上门服务类型",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问需要哪一类上门服务？",
        "clarify_prompt": "抱歉没听清服务类型，请再说一次。",
        "confirm_label": "服务类型",
    },
    "check_in_date": {
        "slot_name": "入住日期",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问计划哪天入住？",
        "clarify_prompt": "请再确认一下入住日期。",
        "confirm_label": "入住日期",
    },
    "check_out_date": {
        "slot_name": "离店日期",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问计划哪天离店？",
        "clarify_prompt": "请再确认一下离店日期。",
        "confirm_label": "离店日期",
    },
    "guest_count": {
        "slot_name": "入住人数",
        "slot_type": "number",
        "is_multi_value": False,
        "default_value": "1",
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["positive_integer"],
        "follow_up_prompt": "请问一共几位入住？",
        "clarify_prompt": "请再确认一下入住人数。",
        "confirm_label": "入住人数",
    },
    "room_count": {
        "slot_name": "房间数量",
        "slot_type": "number",
        "is_multi_value": False,
        "default_value": "1",
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["positive_integer"],
        "follow_up_prompt": "请问需要预订几间房？",
        "clarify_prompt": "请再确认一下房间数量。",
        "confirm_label": "房间数量",
    },
    "plate_pickup_time": {
        "slot_name": "餐盘回收时间",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问希望什么时候回收餐盘？",
        "clarify_prompt": "请再确认一下回收餐盘时间。",
        "confirm_label": "回收时间",
    },
    "pickup_location": {
        "slot_name": "取件位置",
        "slot_type": "location_text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我取件位置。",
        "clarify_prompt": "抱歉没听清取件位置，请再说一次。",
        "confirm_label": "取件位置",
    },
    "dropoff_location": {
        "slot_name": "送达位置",
        "slot_type": "location_text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我送达位置。",
        "clarify_prompt": "抱歉没听清送达位置，请再说一次。",
        "confirm_label": "送达位置",
    },
    "luggage_count": {
        "slot_name": "行李件数",
        "slot_type": "number",
        "is_multi_value": False,
        "default_value": "1",
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["positive_integer"],
        "follow_up_prompt": "请问大概有几件行李？",
        "clarify_prompt": "请再确认一下行李件数。",
        "confirm_label": "行李件数",
    },
    "checkout_time": {
        "slot_name": "退房时间",
        "slot_type": "datetime",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请问您希望现在办理，还是预约具体退房时间？",
        "clarify_prompt": "请再确认一下退房时间。",
        "confirm_label": "退房时间",
    },
    "car_plate_number": {
        "slot_name": "车牌号",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": False,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我需要登记的车牌号。",
        "clarify_prompt": "抱歉没听清车牌号，请再说一次。",
        "confirm_label": "车牌号",
    },
    "bed_count": {
        "slot_name": "加床数量",
        "slot_type": "number",
        "is_multi_value": False,
        "default_value": "1",
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["positive_integer"],
        "follow_up_prompt": "请问需要加几张床？",
        "clarify_prompt": "请再确认一下加床数量。",
        "confirm_label": "加床数量",
    },
    "assistance_topic": {
        "slot_name": "协助事项",
        "slot_type": "text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我您希望人工协助处理什么事项。",
        "clarify_prompt": "抱歉没听清协助事项，请再说一次。",
        "confirm_label": "协助事项",
    },
    "destination": {
        "slot_name": "目的地",
        "slot_type": "location_text",
        "is_multi_value": False,
        "default_value": None,
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": [],
        "follow_up_prompt": "请告诉我目的地。",
        "clarify_prompt": "抱歉没听清目的地，请再说一次。",
        "confirm_label": "目的地",
    },
    "passenger_count": {
        "slot_name": "乘车人数",
        "slot_type": "number",
        "is_multi_value": False,
        "default_value": "1",
        "enum_options": [],
        "allow_llm_guess": True,
        "validation_rules": ["positive_integer"],
        "follow_up_prompt": "请问一共几位乘车？",
        "clarify_prompt": "请再确认一下乘车人数。",
        "confirm_label": "乘车人数",
    },
}

HOTEL_INDUSTRY_PRESET_INTENTS: list[dict[str, object]] = [
    {
        "intent_code": "housekeeping_appointment",
        "intent_name": "预约打扫",
        "description": "为客房预约打扫服务。",
        "priority": 20,
        "slots": [("request_time", True), ("reason", False), ("target_room_number", False)],
    },
    {
        "intent_code": "wakeup_appointment",
        "intent_name": "预约叫醒",
        "description": "为客房预约叫醒服务。",
        "priority": 21,
        "slots": [("wakeup_time", True), ("target_room_number", False)],
    },
    {
        "intent_code": "order_food_delivery",
        "intent_name": "订餐送餐",
        "description": "处理客房送餐诉求。",
        "priority": 22,
        "slots": [("order_items", True), ("delivery_time", True), ("placement_location", False), ("contact_phone", True)],
    },
    {
        "intent_code": "delivery_pickup_parcel_takeout",
        "intent_name": "送取快递外卖",
        "description": "处理送取快递或外卖到客房诉求。",
        "priority": 23,
        "slots": [("service_target", True), ("pickup_location", False), ("dropoff_location", False), ("request_time", False)],
    },
    {
        "intent_code": "urge_processing",
        "intent_name": "催促处理",
        "description": "催促某项服务加急处理。",
        "priority": 24,
        "slots": [("service_target", True), ("reason", False)],
    },
    {
        "intent_code": "deliver_items",
        "intent_name": "运送物品",
        "description": "配送客人需要的物品。",
        "priority": 25,
        "slots": [("item_name", True), ("quantity", True), ("delivery_time", True), ("placement_location", False)],
    },
    {
        "intent_code": "repair",
        "intent_name": "维修设备",
        "description": "处理设备维修诉求。",
        "priority": 26,
        "slots": [("device_name", True), ("issue_description", True), ("allow_entry", True), ("request_time", False)],
    },
    {
        "intent_code": "room_change_or_upgrade",
        "intent_name": "换房或升级房型",
        "description": "处理换房或升级房型请求。",
        "priority": 27,
        "slots": [("change_type", True), ("desired_room_type", False), ("reason", True)],
    },
    {
        "intent_code": "cancel_service",
        "intent_name": "撤销服务",
        "description": "撤销已提交的服务请求。",
        "priority": 28,
        "slots": [("cancel_target", True), ("reason", False)],
    },
    {
        "intent_code": "extend_stay",
        "intent_name": "办理续住",
        "description": "处理续住需求。",
        "priority": 29,
        "slots": [("check_out_date", True), ("reason", False)],
    },
    {
        "intent_code": "complaint",
        "intent_name": "投诉",
        "description": "处理客人投诉诉求。",
        "priority": 30,
        "slots": [("complaint_type", True), ("complaint_detail", True), ("expected_resolution", False), ("contact_phone", False)],
    },
    {
        "intent_code": "deliver_room_card",
        "intent_name": "配送房卡",
        "description": "处理补送房卡需求。",
        "priority": 31,
        "slots": [("card_count", True), ("dropoff_location", True), ("request_time", False)],
    },
    {
        "intent_code": "laundry_service_request",
        "intent_name": "洗衣服务",
        "description": "处理洗衣服务诉求（按服务类提槽）。",
        "priority": 32,
        "slots": [("laundry_service_mode", True), ("request_time", False), ("target_room_number", False)],
    },
    {
        "intent_code": "dryer_service_request",
        "intent_name": "烘干服务",
        "description": "处理烘干服务诉求（按服务类提槽）。",
        "priority": 33,
        "slots": [("dryer_service_mode", True), ("request_time", False), ("target_room_number", False)],
    },
    {
        "intent_code": "door_to_door_service",
        "intent_name": "上门服务",
        "description": "处理上门服务诉求。",
        "priority": 34,
        "slots": [("service_type", True), ("request_time", True), ("allow_entry", False)],
    },
    {
        "intent_code": "reserve_room",
        "intent_name": "预定房间",
        "description": "处理客房预订（简版）。",
        "priority": 35,
        "slots": [("check_in_date", True), ("check_out_date", True), ("guest_count", True), ("contact_phone", True)],
    },
    {
        "intent_code": "late_checkout",
        "intent_name": "延迟退房",
        "description": "处理延迟退房申请。",
        "priority": 36,
        "slots": [("extended_checkout_time", True), ("reason", False)],
    },
    {
        "intent_code": "collect_tableware",
        "intent_name": "回收餐盘",
        "description": "处理餐盘回收诉求。",
        "priority": 37,
        "slots": [("plate_pickup_time", True), ("placement_location", False)],
    },
    {
        "intent_code": "luggage_delivery_pickup",
        "intent_name": "送取行李",
        "description": "处理行李送取诉求。",
        "priority": 38,
        "slots": [("luggage_count", True), ("pickup_location", True), ("dropoff_location", True), ("request_time", False)],
    },
    {
        "intent_code": "checkout_request",
        "intent_name": "退房",
        "description": "处理退房诉求。",
        "priority": 39,
        "slots": [("checkout_time", True), ("contact_phone", False)],
    },
    {
        "intent_code": "register_license_plate",
        "intent_name": "登记车牌",
        "description": "处理停车车牌登记诉求。",
        "priority": 40,
        "slots": [("car_plate_number", True), ("request_time", False), ("target_room_number", False)],
    },
    {
        "intent_code": "add_extra_bed",
        "intent_name": "加床",
        "description": "处理客房加床诉求。",
        "priority": 41,
        "slots": [("bed_count", True), ("request_time", False)],
    },
    {
        "intent_code": "human_assistance",
        "intent_name": "人工协助",
        "description": "处理需要人工介入的协助诉求。",
        "priority": 42,
        "slots": [("assistance_topic", True), ("contact_phone", False)],
    },
    {
        "intent_code": "taxi_service",
        "intent_name": "叫车服务",
        "description": "处理叫车服务诉求。",
        "priority": 43,
        "slots": [("destination", True), ("request_time", True), ("passenger_count", True), ("contact_phone", True)],
    },
]

HOTEL_INDUSTRY_PRESET_EXAMPLE_UTTERANCES: dict[str, list[str]] = {
    "housekeeping_appointment": ["帮我预约打扫", "下午两点来打扫房间"],
    "wakeup_appointment": ["明早七点叫醒我", "帮我设置叫醒服务"],
    "order_food_delivery": ["帮我送一份晚餐到房间", "我要点餐送到客房"],
    "delivery_pickup_parcel_takeout": ["帮我把外卖送上来", "有快递麻烦送到房间"],
    "urge_processing": ["我刚才报修怎么还没来", "麻烦催一下送物"],
    "deliver_items": ["给我送两瓶水", "送一双拖鞋到房间"],
    "repair": ["空调不制冷，来修一下", "电视打不开了"],
    "room_change_or_upgrade": ["我想换个安静点的房间", "可以升级房型吗"],
    "cancel_service": ["刚才的送餐取消", "不用送物了，帮我取消"],
    "extend_stay": ["我想续住一晚", "帮我办理续住"],
    "complaint": ["我要投诉一下卫生问题", "服务态度不太好，我要反馈"],
    "deliver_room_card": ["帮我送一张房卡", "房卡丢了送一张上来"],
    "laundry_service_request": ["帮我安排送洗衣服", "我需要洗衣服务"],
    "dryer_service_request": ["衣服可以帮我烘干吗", "我需要烘干服务"],
    "door_to_door_service": ["请安排上门服务", "麻烦上门处理一下"],
    "reserve_room": ["帮我预订明晚一间房", "我要订房，住两晚"],
    "late_checkout": ["我想延迟退房到两点", "可以晚一点退房吗"],
    "collect_tableware": ["餐盘可以来收一下吗", "请帮我回收餐具"],
    "luggage_delivery_pickup": ["帮我把行李送到大堂", "麻烦来取一下行李"],
    "checkout_request": ["我要办理退房", "现在可以退房吗"],
    "register_license_plate": ["帮我登记一下车牌", "停车车牌需要登记"],
    "add_extra_bed": ["房间可以加床吗", "帮我加一张床"],
    "human_assistance": ["我想转人工", "请人工客服帮我处理"],
    "taxi_service": ["帮我叫辆车去机场", "现在可以帮我打车吗"],
}

INDUSTRY_PRESET_HOTEL_CODE = "hotel"
INDUSTRY_PRESET_HOTEL_NAME = "酒店行业"
PRESET_DEFAULT_CONFIRMATION_TEMPLATE = "好的，已为您记录 {summary}，请确认是否这样安排。"
PRESET_DEFAULT_COMPLETION_TEMPLATE = "好的，{summary} 已为您安排，请稍候。"
PRESET_DEFAULT_MORE_HELP_TEMPLATE = "请问还需要其他帮助吗？"
PRESET_DEFAULT_CANCEL_TEMPLATE = "好的，本次需求已取消。"


def _get_hotel_preset_intent_template_map() -> dict[str, dict[str, object]]:
    template_map: dict[str, dict[str, object]] = {}
    for template in HOTEL_INDUSTRY_PRESET_INTENTS:
        intent_code = str(template.get("intent_code", "")).strip()
        if intent_code:
            template_map[intent_code] = template
    return template_map


def _get_hotel_preset_intent_slots(intent_template: dict[str, object]) -> list[tuple[str, bool]]:
    slots = cast(list[tuple[str, bool]], intent_template.get("slots", []))
    return [(slot_key, is_required) for slot_key, is_required in slots if slot_key]


def _build_hotel_industry_preset() -> IndustryPresetRead:
    intents: list[IndustryPresetIntentRead] = []
    for intent_template in HOTEL_INDUSTRY_PRESET_INTENTS:
        slots: list[IndustryPresetSlotRead] = []
        for slot_key, is_required_default in _get_hotel_preset_intent_slots(intent_template):
            slot_template = HOTEL_INDUSTRY_PRESET_SLOT_TEMPLATES.get(slot_key)
            if slot_template is None:
                continue

            slots.append(
                IndustryPresetSlotRead(
                    slot_key=slot_key,
                    slot_name=str(slot_template.get("slot_name", slot_key)),
                    slot_type=str(slot_template.get("slot_type", "text")),
                    is_required_default=is_required_default,
                    description=f"槽位：{slot_key}",
                )
            )

        intents.append(
            IndustryPresetIntentRead(
                intent_code=str(intent_template.get("intent_code", "")),
                intent_name=str(intent_template.get("intent_name", "")),
                description=str(intent_template.get("description", "")) or None,
                slots=slots,
            )
        )

    return IndustryPresetRead(
        industry_code=INDUSTRY_PRESET_HOTEL_CODE,
        industry_name=INDUSTRY_PRESET_HOTEL_NAME,
        intents=intents,
    )


def _resolve_industry_preset(industry_code: str) -> IndustryPresetRead:
    normalized = industry_code.strip().lower()
    if normalized != INDUSTRY_PRESET_HOTEL_CODE:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Industry preset not found.",
        )
    return _build_hotel_industry_preset()


def get_industry_preset(industry_code: str) -> IndustryPresetRead:
    return _resolve_industry_preset(industry_code)


def _find_service_intent_index_by_code(hotel_code: str, intent_code: str) -> int | None:
    items = _service_intent_store.setdefault(hotel_code, [])
    for index, item in enumerate(items):
        if item.intent_code == intent_code:
            return index
    return None


def _find_slot_definition_index_by_key(hotel_code: str, slot_key: str) -> int | None:
    items = _slot_definition_store.setdefault(hotel_code, [])
    for index, item in enumerate(items):
        if item.slot_key == slot_key:
            return index
    return None


def _find_binding_index(hotel_code: str, service_intent_id: str, slot_id: str) -> int | None:
    items = _intent_slot_binding_store.setdefault(hotel_code, [])
    for index, item in enumerate(items):
        if item.service_intent_id == service_intent_id and item.slot_id == slot_id:
            return index
    return None


def _build_preset_service_intent_create_payload(intent_template: dict[str, object]) -> ServiceIntentCreate:
    intent_code = str(intent_template.get("intent_code", "")).strip()
    return ServiceIntentCreate(
        intent_code=intent_code,
        intent_name=str(intent_template.get("intent_name", "")).strip(),
        description=str(intent_template.get("description", "")).strip() or None,
        example_utterances=list(HOTEL_INDUSTRY_PRESET_EXAMPLE_UTTERANCES.get(intent_code, [])),
        priority=int(intent_template.get("priority", 100)),
        confirmation_template=PRESET_DEFAULT_CONFIRMATION_TEMPLATE,
        completion_template=PRESET_DEFAULT_COMPLETION_TEMPLATE,
        more_help_template=PRESET_DEFAULT_MORE_HELP_TEMPLATE,
        cancel_template=PRESET_DEFAULT_CANCEL_TEMPLATE,
        is_enabled=True,
    )


def _build_preset_slot_definition_create_payload(slot_key: str) -> SlotDefinitionCreate:
    slot_template = HOTEL_INDUSTRY_PRESET_SLOT_TEMPLATES[slot_key]
    return SlotDefinitionCreate(
        slot_key=slot_key,
        slot_name=str(slot_template.get("slot_name", slot_key)),
        slot_type=str(slot_template.get("slot_type", "text")),
        is_multi_value=bool(slot_template.get("is_multi_value", False)),
        default_value=cast(str | None, slot_template.get("default_value")),
        enum_options=list(cast(list[str], slot_template.get("enum_options", []))),
        allow_llm_guess=bool(slot_template.get("allow_llm_guess", True)),
        validation_rules=list(cast(list[str], slot_template.get("validation_rules", []))),
        follow_up_prompt=str(slot_template.get("follow_up_prompt", "请补充这项信息。")),
        clarify_prompt=str(slot_template.get("clarify_prompt", "抱歉没听清，请再说一次。")),
        confirm_label=str(slot_template.get("confirm_label", slot_key)),
        is_enabled=True,
    )


def _find_hotel_preset_intent_template(
    *,
    intent_name: str | None = None,
    intent_code: str | None = None,
) -> dict[str, object] | None:
    normalized_code = _normalize_text(intent_code or "")
    if normalized_code:
        for intent_template in HOTEL_INDUSTRY_PRESET_INTENTS:
            template_code = str(intent_template.get("intent_code", "")).strip()
            if template_code and _normalize_text(template_code) == normalized_code:
                return intent_template

    normalized_name = _normalize_text(intent_name or "")
    if not normalized_name:
        return None

    for intent_template in HOTEL_INDUSTRY_PRESET_INTENTS:
        template_name = str(intent_template.get("intent_name", "")).strip()
        if template_name and _normalize_text(template_name) == normalized_name:
            return intent_template

    return None


def _build_hotel_preset_slot_alias_to_key_map() -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for slot_key, slot_template in HOTEL_INDUSTRY_PRESET_SLOT_TEMPLATES.items():
        alias_candidates = (
            slot_key,
            str(slot_template.get("slot_name", "")),
            str(slot_template.get("confirm_label", "")),
        )
        for alias in alias_candidates:
            normalized_alias = _normalize_text(alias)
            if normalized_alias:
                alias_map.setdefault(normalized_alias, slot_key)
    return alias_map


def _resolve_hotel_preset_slot_pairs(
    *,
    intent_template: dict[str, object],
    preferred_slot_keys: list[str] | None,
    required_slot_keys: list[str] | None = None,
    optional_slot_keys: list[str] | None = None,
) -> list[tuple[str, bool]]:
    default_slots = _get_hotel_preset_intent_slots(intent_template)
    slot_alias_to_key = _build_hotel_preset_slot_alias_to_key_map()
    has_required_or_optional = bool(required_slot_keys or optional_slot_keys)
    if has_required_or_optional:
        resolved_slots: list[tuple[str, bool]] = []
        seen_slot_keys: set[str] = set()
        unknown_slots: list[str] = []
        slot_groups: list[tuple[list[str] | None, bool]] = [
            (required_slot_keys, True),
            (optional_slot_keys, False),
        ]

        for slot_group, is_required in slot_groups:
            for slot_text in slot_group or []:
                normalized_slot = _normalize_text(slot_text)
                if not normalized_slot:
                    continue
                slot_key = slot_alias_to_key.get(normalized_slot)
                if not slot_key:
                    unknown_slots.append(slot_text)
                    continue
                if slot_key in seen_slot_keys:
                    continue
                seen_slot_keys.add(slot_key)
                resolved_slots.append((slot_key, is_required))

        if unknown_slots:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown slot labels: {', '.join(unknown_slots)}",
            )

        return resolved_slots

    if not preferred_slot_keys:
        return default_slots

    default_required_map = {slot_key: is_required for slot_key, is_required in default_slots}
    resolved_slots: list[tuple[str, bool]] = []
    seen_slot_keys: set[str] = set()
    unknown_slots: list[str] = []

    for slot_text in preferred_slot_keys:
        normalized_slot = _normalize_text(slot_text)
        if not normalized_slot:
            continue

        slot_key = slot_alias_to_key.get(normalized_slot)
        if not slot_key:
            unknown_slots.append(slot_text)
            continue
        if slot_key in seen_slot_keys:
            continue

        seen_slot_keys.add(slot_key)
        resolved_slots.append((slot_key, default_required_map.get(slot_key, True)))

    if resolved_slots:
        return resolved_slots

    if unknown_slots:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown slot labels: {', '.join(unknown_slots)}",
        )

    return default_slots


def ensure_service_intent_slot_bindings_from_hotel_preset(
    hotel_code: str,
    *,
    service_intent_id: str,
    service_intent_name: str,
    service_intent_code: str | None = None,
    preferred_slot_keys: list[str] | None = None,
    required_slot_keys: list[str] | None = None,
    optional_slot_keys: list[str] | None = None,
) -> int:
    intent_template = _find_hotel_preset_intent_template(
        intent_name=service_intent_name,
        intent_code=service_intent_code,
    )
    if intent_template is None:
        return 0

    slot_pairs = _resolve_hotel_preset_slot_pairs(
        intent_template=intent_template,
        preferred_slot_keys=preferred_slot_keys,
        required_slot_keys=required_slot_keys,
        optional_slot_keys=optional_slot_keys,
    )
    if not slot_pairs:
        return 0

    service_intent = get_service_intent(hotel_code, service_intent_id)
    slot_items = _slot_definition_store.setdefault(hotel_code, [])
    binding_items = _intent_slot_binding_store.setdefault(hotel_code, [])
    changed = False
    display_order = 1
    applied_count = 0

    for slot_key, slot_is_required in slot_pairs:
        if slot_key not in HOTEL_INDUSTRY_PRESET_SLOT_TEMPLATES:
            continue

        slot_index = _find_slot_definition_index_by_key(hotel_code, slot_key)
        if slot_index is None:
            slot_payload = _build_preset_slot_definition_create_payload(slot_key)
            slot_record = build_slot_definition_record(hotel_code, slot_payload)
            slot_items.append(slot_record)
            changed = True
        else:
            existing_slot = slot_items[slot_index]
            if not existing_slot.is_enabled:
                slot_items[slot_index] = existing_slot.model_copy(update={"is_enabled": True})
                changed = True
            slot_record = slot_items[slot_index]

        binding_index = _find_binding_index(hotel_code, service_intent.id, slot_record.id)
        if binding_index is None:
            binding_payload = IntentSlotBindingCreate(
                service_intent_id=service_intent.id,
                slot_id=slot_record.id,
                display_order=display_order,
                is_required=slot_is_required,
                override_default_value=None,
                override_follow_up_prompt=None,
                override_clarify_prompt=None,
                override_validation_rules=[],
                is_enabled=True,
            )
            binding_items.append(build_intent_slot_binding_record(hotel_code, binding_payload))
            changed = True
        else:
            existing_binding = binding_items[binding_index]
            binding_updates: dict[str, object] = {}
            if existing_binding.display_order != display_order:
                binding_updates["display_order"] = display_order
            if existing_binding.is_required != slot_is_required:
                binding_updates["is_required"] = slot_is_required
            if not existing_binding.is_enabled:
                binding_updates["is_enabled"] = True

            if binding_updates:
                binding_items[binding_index] = existing_binding.model_copy(update=binding_updates)
                changed = True

        applied_count += 1
        display_order += 1

    if changed:
        _persist_service_config_state()

    return applied_count


def apply_industry_preset(
    hotel_code: str,
    industry_code: str,
    payload: IndustryPresetApplyRequest,
) -> IndustryPresetApplyResponse:
    _ = _resolve_industry_preset(industry_code)
    intent_template_map = _get_hotel_preset_intent_template_map()

    selection_by_code = {selection.intent_code: selection for selection in payload.intents}
    if selection_by_code:
        unknown_intent_codes = sorted(set(selection_by_code) - set(intent_template_map))
        if unknown_intent_codes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown preset intent codes: {', '.join(unknown_intent_codes)}",
            )

    created_intent_count = 0
    updated_intent_count = 0
    created_slot_count = 0
    updated_slot_count = 0
    created_binding_count = 0
    updated_binding_count = 0
    applied_intent_count = 0

    for intent_template in HOTEL_INDUSTRY_PRESET_INTENTS:
        intent_code = str(intent_template.get("intent_code", "")).strip()
        if not intent_code:
            continue

        if selection_by_code and intent_code not in selection_by_code:
            continue

        intent_selection = selection_by_code.get(intent_code)
        if intent_selection is not None and not intent_selection.enabled:
            continue

        intent_index = _find_service_intent_index_by_code(hotel_code, intent_code)
        service_intent_items = _service_intent_store.setdefault(hotel_code, [])
        intent_record: ServiceIntentRecord

        if intent_index is None:
            intent_payload = _build_preset_service_intent_create_payload(intent_template)
            intent_record = build_service_intent_record(hotel_code, intent_payload)
            service_intent_items.append(intent_record)
            created_intent_count += 1
        else:
            existing_intent = service_intent_items[intent_index]
            updates: dict[str, object] = {}
            intent_name = str(intent_template.get("intent_name", "")).strip()
            description = str(intent_template.get("description", "")).strip() or None
            priority = int(intent_template.get("priority", existing_intent.priority))

            if existing_intent.intent_name != intent_name:
                updates["intent_name"] = intent_name
            if existing_intent.description != description:
                updates["description"] = description
            if existing_intent.priority != priority:
                updates["priority"] = priority
            if not existing_intent.is_enabled:
                updates["is_enabled"] = True
            if not existing_intent.example_utterances:
                preset_examples = HOTEL_INDUSTRY_PRESET_EXAMPLE_UTTERANCES.get(intent_code, [])
                if preset_examples:
                    updates["example_utterances"] = list(preset_examples)

            if updates:
                service_intent_items[intent_index] = existing_intent.model_copy(update=updates)
                updated_intent_count += 1

            intent_record = service_intent_items[intent_index]

        applied_intent_count += 1

        default_slots = _get_hotel_preset_intent_slots(intent_template)
        slot_selection_by_key = {
            slot_selection.slot_key: slot_selection
            for slot_selection in (intent_selection.slot_selections if intent_selection else [])
        }

        if slot_selection_by_key:
            allowed_slot_keys = {slot_key for slot_key, _ in default_slots}
            unknown_slot_keys = sorted(set(slot_selection_by_key) - allowed_slot_keys)
            if unknown_slot_keys:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Unknown slot keys for intent '{intent_code}': "
                        f"{', '.join(unknown_slot_keys)}"
                    ),
                )

        display_order = 1
        for slot_key, default_is_required in default_slots:
            slot_selection = slot_selection_by_key.get(slot_key)
            slot_enabled = True if slot_selection is None else slot_selection.enabled
            slot_is_required = (
                default_is_required
                if slot_selection is None or slot_selection.is_required is None
                else slot_selection.is_required
            )

            slot_index = _find_slot_definition_index_by_key(hotel_code, slot_key)
            slot_items = _slot_definition_store.setdefault(hotel_code, [])
            slot_record: SlotDefinitionRecord | None = None

            if slot_enabled:
                if slot_index is None:
                    slot_payload = _build_preset_slot_definition_create_payload(slot_key)
                    slot_record = build_slot_definition_record(hotel_code, slot_payload)
                    slot_items.append(slot_record)
                    created_slot_count += 1
                else:
                    existing_slot = slot_items[slot_index]
                    if not existing_slot.is_enabled:
                        slot_items[slot_index] = existing_slot.model_copy(update={"is_enabled": True})
                        updated_slot_count += 1
                    slot_record = slot_items[slot_index]
            elif slot_index is not None:
                slot_record = slot_items[slot_index]

            if slot_record is None:
                continue

            binding_index = _find_binding_index(hotel_code, intent_record.id, slot_record.id)
            binding_items = _intent_slot_binding_store.setdefault(hotel_code, [])

            if not slot_enabled:
                if binding_index is not None and binding_items[binding_index].is_enabled:
                    binding_items[binding_index] = binding_items[binding_index].model_copy(
                        update={"is_enabled": False}
                    )
                    updated_binding_count += 1
                continue

            if binding_index is None:
                binding_payload = IntentSlotBindingCreate(
                    service_intent_id=intent_record.id,
                    slot_id=slot_record.id,
                    display_order=display_order,
                    is_required=slot_is_required,
                    override_default_value=None,
                    override_follow_up_prompt=None,
                    override_clarify_prompt=None,
                    override_validation_rules=[],
                    is_enabled=True,
                )
                binding_items.append(build_intent_slot_binding_record(hotel_code, binding_payload))
                created_binding_count += 1
            else:
                existing_binding = binding_items[binding_index]
                binding_updates: dict[str, object] = {}
                if existing_binding.display_order != display_order:
                    binding_updates["display_order"] = display_order
                if existing_binding.is_required != slot_is_required:
                    binding_updates["is_required"] = slot_is_required
                if not existing_binding.is_enabled:
                    binding_updates["is_enabled"] = True

                if binding_updates:
                    binding_items[binding_index] = existing_binding.model_copy(update=binding_updates)
                    updated_binding_count += 1

            display_order += 1

    _persist_service_config_state()

    return IndustryPresetApplyResponse(
        industry_code=INDUSTRY_PRESET_HOTEL_CODE,
        applied_intent_count=applied_intent_count,
        created_intent_count=created_intent_count,
        updated_intent_count=updated_intent_count,
        created_slot_count=created_slot_count,
        updated_slot_count=updated_slot_count,
        created_binding_count=created_binding_count,
        updated_binding_count=updated_binding_count,
    )


def _default_retrieval_strategy_record(hotel_code: str) -> RetrievalStrategyConfigRead:
    return RetrievalStrategyConfigRead(
        hotel_code=hotel_code,
        focus_guard_enabled=True,
        existence_consistency_guard_enabled=True,
        object_alias_groups=deepcopy(DEFAULT_RETRIEVAL_OBJECT_ALIAS_GROUPS),
        object_group_labels=deepcopy(DEFAULT_RETRIEVAL_OBJECT_GROUP_LABELS),
        object_query_expansion_templates=deepcopy(DEFAULT_RETRIEVAL_QUERY_EXPANSION_TEMPLATES),
        existence_query_markers=deepcopy(DEFAULT_EXISTENCE_QUERY_MARKERS),
        existence_negative_prefixes=deepcopy(DEFAULT_EXISTENCE_NEGATIVE_PREFIXES),
        existence_positive_prefixes=deepcopy(DEFAULT_EXISTENCE_POSITIVE_PREFIXES),
        existence_positive_hints=deepcopy(DEFAULT_EXISTENCE_POSITIVE_HINTS),
        service_slot_follow_up_templates=deepcopy(DEFAULT_SERVICE_SLOT_FOLLOW_UP_TEMPLATES),
        service_slot_clarify_templates=deepcopy(DEFAULT_SERVICE_SLOT_CLARIFY_TEMPLATES),
    )


_retrieval_strategy_store: dict[str, RetrievalStrategyConfigRead] = {
    "demo-hotel": _default_retrieval_strategy_record("demo-hotel")
}

_STATE_STORE = get_state_store()
_SERVICE_CONFIG_STATE_NAMESPACE = "service_config"
_SERVICE_CONFIG_STATE_LOCK = threading.RLock()
_SERVICE_INTENT_STORE_KEY = "service_intent_store"
_SLOT_DEFINITION_STORE_KEY = "slot_definition_store"
_INTENT_SLOT_BINDING_STORE_KEY = "intent_slot_binding_store"
_ITEM_CATALOG_STORE_KEY = "item_catalog_store"
_RETRIEVAL_STRATEGY_STORE_KEY = "retrieval_strategy_store"


def _hydrate_service_config_state() -> None:
    global _service_intent_store
    global _slot_definition_store
    global _intent_slot_binding_store
    global _item_catalog_store
    global _retrieval_strategy_store

    raw_service_intent_store = _STATE_STORE.load_json(
        _SERVICE_CONFIG_STATE_NAMESPACE,
        _SERVICE_INTENT_STORE_KEY,
        default=None,
    )
    if isinstance(raw_service_intent_store, dict):
        loaded_service_intent_store: dict[str, list[ServiceIntentRecord]] = {}
        for hotel_code, items in raw_service_intent_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[ServiceIntentRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(ServiceIntentRecord(**item))
                except Exception:
                    continue
            loaded_service_intent_store[hotel_code] = parsed_items
        _service_intent_store = loaded_service_intent_store

    raw_slot_definition_store = _STATE_STORE.load_json(
        _SERVICE_CONFIG_STATE_NAMESPACE,
        _SLOT_DEFINITION_STORE_KEY,
        default=None,
    )
    if isinstance(raw_slot_definition_store, dict):
        loaded_slot_definition_store: dict[str, list[SlotDefinitionRecord]] = {}
        for hotel_code, items in raw_slot_definition_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[SlotDefinitionRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(SlotDefinitionRecord(**item))
                except Exception:
                    continue
            loaded_slot_definition_store[hotel_code] = parsed_items
        _slot_definition_store = loaded_slot_definition_store

    raw_intent_slot_binding_store = _STATE_STORE.load_json(
        _SERVICE_CONFIG_STATE_NAMESPACE,
        _INTENT_SLOT_BINDING_STORE_KEY,
        default=None,
    )
    if isinstance(raw_intent_slot_binding_store, dict):
        loaded_intent_slot_binding_store: dict[str, list[IntentSlotBindingRecord]] = {}
        for hotel_code, items in raw_intent_slot_binding_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[IntentSlotBindingRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(IntentSlotBindingRecord(**item))
                except Exception:
                    continue
            loaded_intent_slot_binding_store[hotel_code] = parsed_items
        _intent_slot_binding_store = loaded_intent_slot_binding_store

    raw_item_catalog_store = _STATE_STORE.load_json(
        _SERVICE_CONFIG_STATE_NAMESPACE,
        _ITEM_CATALOG_STORE_KEY,
        default=None,
    )
    if isinstance(raw_item_catalog_store, dict):
        loaded_item_catalog_store: dict[str, list[ItemCatalogRecord]] = {}
        for hotel_code, items in raw_item_catalog_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[ItemCatalogRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(ItemCatalogRecord(**item))
                except Exception:
                    continue
            loaded_item_catalog_store[hotel_code] = parsed_items
        _item_catalog_store = loaded_item_catalog_store

    raw_retrieval_strategy_store = _STATE_STORE.load_json(
        _SERVICE_CONFIG_STATE_NAMESPACE,
        _RETRIEVAL_STRATEGY_STORE_KEY,
        default=None,
    )
    if isinstance(raw_retrieval_strategy_store, dict):
        loaded_retrieval_strategy_store: dict[str, RetrievalStrategyConfigRead] = {}
        for hotel_code, item in raw_retrieval_strategy_store.items():
            if not isinstance(hotel_code, str) or not isinstance(item, dict):
                continue
            try:
                loaded_retrieval_strategy_store[hotel_code] = RetrievalStrategyConfigRead(**item)
            except Exception:
                continue
        _retrieval_strategy_store = loaded_retrieval_strategy_store


def _persist_service_config_state() -> None:
    with _SERVICE_CONFIG_STATE_LOCK:
        _STATE_STORE.save_json(
            _SERVICE_CONFIG_STATE_NAMESPACE,
            _SERVICE_INTENT_STORE_KEY,
            model_dump_jsonable(_service_intent_store),
        )
        _STATE_STORE.save_json(
            _SERVICE_CONFIG_STATE_NAMESPACE,
            _SLOT_DEFINITION_STORE_KEY,
            model_dump_jsonable(_slot_definition_store),
        )
        _STATE_STORE.save_json(
            _SERVICE_CONFIG_STATE_NAMESPACE,
            _INTENT_SLOT_BINDING_STORE_KEY,
            model_dump_jsonable(_intent_slot_binding_store),
        )
        _STATE_STORE.save_json(
            _SERVICE_CONFIG_STATE_NAMESPACE,
            _ITEM_CATALOG_STORE_KEY,
            model_dump_jsonable(_item_catalog_store),
        )
        _STATE_STORE.save_json(
            _SERVICE_CONFIG_STATE_NAMESPACE,
            _RETRIEVAL_STRATEGY_STORE_KEY,
            model_dump_jsonable(_retrieval_strategy_store),
        )


_hydrate_service_config_state()

StoreRecordT = TypeVar(
    "StoreRecordT",
    ServiceIntentRecord,
    SlotDefinitionRecord,
    IntentSlotBindingRecord,
    ItemCatalogRecord,
)


def _list_store_items(store: dict[str, list[StoreRecordT]], hotel_code: str) -> list[StoreRecordT]:
    return store.get(hotel_code, [])


def _normalize_string_list(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.strip()
        if not normalized:
            continue
        key = normalized.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
    return deduped


def _normalize_object_alias_groups(payload: dict[str, list[str]]) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {}
    for group, aliases in payload.items():
        group_key = group.strip()
        if not group_key:
            continue
        normalized_aliases = _normalize_string_list(aliases)
        if normalized_aliases:
            normalized[group_key] = normalized_aliases
    return normalized


def _normalize_object_group_labels(payload: dict[str, str]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for group, label in payload.items():
        group_key = group.strip()
        label_value = label.strip()
        if not group_key or not label_value:
            continue
        normalized[group_key] = label_value
    return normalized


def _normalize_query_expansion_templates(
    payload: dict[str, dict[str, list[str]]],
) -> dict[str, dict[str, list[str]]]:
    normalized: dict[str, dict[str, list[str]]] = {}
    for group, templates in payload.items():
        group_key = group.strip()
        if not group_key:
            continue
        normalized_templates: dict[str, list[str]] = {}
        for template_key, values in templates.items():
            key = template_key.strip()
            if not key:
                continue
            normalized_values = _normalize_string_list(values)
            if normalized_values:
                normalized_templates[key] = normalized_values
        if normalized_templates:
            normalized[group_key] = normalized_templates
    return normalized


def _normalize_slot_prompt_templates(payload: dict[str, list[str]]) -> dict[str, list[str]]:
    normalized: dict[str, list[str]] = {}
    for key, values in payload.items():
        template_key = key.strip()
        if not template_key:
            continue
        normalized_values = _normalize_string_list(values)
        if normalized_values:
            normalized[template_key] = normalized_values
    return normalized


def _ensure_unique_service_intent_code(
    hotel_code: str,
    intent_code: str,
    *,
    exclude_id: str | None = None,
) -> None:
    duplicated = next(
        (
            item
            for item in _service_intent_store.get(hotel_code, [])
            if item.intent_code == intent_code and item.id != exclude_id
        ),
        None,
    )

    if duplicated is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Service intent code already exists.",
        )


def get_service_intent(hotel_code: str, service_intent_id: str) -> ServiceIntentRecord:
    for item in _service_intent_store.get(hotel_code, []):
        if item.id == service_intent_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Service intent not found.")


def get_slot_definition(hotel_code: str, slot_id: str) -> SlotDefinitionRecord:
    for item in _slot_definition_store.get(hotel_code, []):
        if item.id == slot_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Slot definition not found.")


def get_intent_slot_binding(hotel_code: str, binding_id: str) -> IntentSlotBindingRecord:
    for item in _intent_slot_binding_store.get(hotel_code, []):
        if item.id == binding_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Intent slot binding not found.")


def get_item_catalog_item(hotel_code: str, item_id: str) -> ItemCatalogRecord:
    for item in _item_catalog_store.get(hotel_code, []):
        if item.id == item_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item catalog item not found.")


def get_item_catalog_template(template_code: str) -> ItemCatalogTemplateRead:
    return _resolve_item_catalog_template(template_code)


def apply_item_catalog_template(hotel_code: str, template_code: str) -> ItemCatalogTemplateApplyResponse:
    template = _resolve_item_catalog_template(template_code)
    items = _item_catalog_store.setdefault(hotel_code, [])
    created_count = 0
    updated_count = 0

    for template_item in template.items:
        payload = ItemCatalogCreate(**template_item.model_dump())
        existing_index = _find_item_catalog_index_by_name(hotel_code, payload.item_name)
        if existing_index is None:
            items.append(build_item_catalog_record(hotel_code, payload))
            created_count += 1
            continue

        existing = items[existing_index]
        updated = ItemCatalogRecord(id=existing.id, hotel_code=hotel_code, **payload.model_dump())
        if updated.model_dump() != existing.model_dump():
            items[existing_index] = updated
            updated_count += 1

    _persist_service_config_state()

    return ItemCatalogTemplateApplyResponse(
        template_code=template.template_code,
        applied_count=template.total,
        created_count=created_count,
        updated_count=updated_count,
    )


def list_service_intents(hotel_code: str) -> ServiceIntentListResponse:
    items = _list_store_items(_service_intent_store, hotel_code)
    return ServiceIntentListResponse(items=items, total=len(items))


def create_service_intent(hotel_code: str, payload: ServiceIntentCreate) -> ServiceIntentRead:
    _ensure_unique_service_intent_code(hotel_code, payload.intent_code)
    record = build_service_intent_record(hotel_code, payload)
    _service_intent_store.setdefault(hotel_code, []).append(record)
    _persist_service_config_state()
    return record


def update_service_intent(
    hotel_code: str,
    service_intent_id: str,
    payload: ServiceIntentUpdate,
) -> ServiceIntentRead:
    items = _service_intent_store.get(hotel_code, [])
    _ensure_unique_service_intent_code(hotel_code, payload.intent_code, exclude_id=service_intent_id)

    for index, item in enumerate(items):
        if item.id == service_intent_id:
            updated = ServiceIntentRecord(id=item.id, hotel_code=hotel_code, **payload.model_dump())
            items[index] = updated
            _persist_service_config_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Service intent not found.")


def delete_service_intent(hotel_code: str, service_intent_id: str) -> None:
    items = _service_intent_store.get(hotel_code, [])
    filtered = [item for item in items if item.id != service_intent_id]

    if len(filtered) == len(items):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Service intent not found.")

    _service_intent_store[hotel_code] = filtered
    _intent_slot_binding_store[hotel_code] = [
        item
        for item in _intent_slot_binding_store.get(hotel_code, [])
        if item.service_intent_id != service_intent_id
    ]
    _persist_service_config_state()


def list_slot_definitions(hotel_code: str) -> SlotDefinitionListResponse:
    items = _list_store_items(_slot_definition_store, hotel_code)
    return SlotDefinitionListResponse(items=items, total=len(items))


def create_slot_definition(hotel_code: str, payload: SlotDefinitionCreate) -> SlotDefinitionRead:
    record = build_slot_definition_record(hotel_code, payload)
    _slot_definition_store.setdefault(hotel_code, []).append(record)
    _persist_service_config_state()
    return record


def update_slot_definition(hotel_code: str, slot_id: str, payload: SlotDefinitionUpdate) -> SlotDefinitionRead:
    items = _slot_definition_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == slot_id:
            updated = SlotDefinitionRecord(id=item.id, hotel_code=hotel_code, **payload.model_dump())
            items[index] = updated
            _persist_service_config_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Slot definition not found.")


def delete_slot_definition(hotel_code: str, slot_id: str) -> None:
    items = _slot_definition_store.get(hotel_code, [])
    filtered = [item for item in items if item.id != slot_id]

    if len(filtered) == len(items):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Slot definition not found.")

    _slot_definition_store[hotel_code] = filtered
    _intent_slot_binding_store[hotel_code] = [
        item for item in _intent_slot_binding_store.get(hotel_code, []) if item.slot_id != slot_id
    ]
    _persist_service_config_state()


def list_intent_slot_bindings(
    hotel_code: str,
    *,
    service_intent_id: str | None = None,
) -> IntentSlotBindingListResponse:
    items = _list_store_items(_intent_slot_binding_store, hotel_code)

    if service_intent_id:
        items = [item for item in items if item.service_intent_id == service_intent_id]

    items = sorted(items, key=lambda item: (item.service_intent_id, item.display_order))
    return IntentSlotBindingListResponse(items=items, total=len(items))


def create_intent_slot_binding(
    hotel_code: str,
    payload: IntentSlotBindingCreate,
) -> IntentSlotBindingRead:
    _ = get_service_intent(hotel_code, payload.service_intent_id)
    _ = get_slot_definition(hotel_code, payload.slot_id)
    record = build_intent_slot_binding_record(hotel_code, payload)
    _intent_slot_binding_store.setdefault(hotel_code, []).append(record)
    _persist_service_config_state()
    return record


def update_intent_slot_binding(
    hotel_code: str,
    binding_id: str,
    payload: IntentSlotBindingUpdate,
) -> IntentSlotBindingRead:
    items = _intent_slot_binding_store.get(hotel_code, [])
    _ = get_service_intent(hotel_code, payload.service_intent_id)
    _ = get_slot_definition(hotel_code, payload.slot_id)

    for index, item in enumerate(items):
        if item.id == binding_id:
            updated = IntentSlotBindingRecord(id=item.id, hotel_code=hotel_code, **payload.model_dump())
            items[index] = updated
            _persist_service_config_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Intent slot binding not found.")


def delete_intent_slot_binding(hotel_code: str, binding_id: str) -> None:
    items = _intent_slot_binding_store.get(hotel_code, [])
    filtered = [item for item in items if item.id != binding_id]

    if len(filtered) == len(items):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Intent slot binding not found.")

    _intent_slot_binding_store[hotel_code] = filtered
    _persist_service_config_state()


def list_item_catalog(hotel_code: str) -> ItemCatalogListResponse:
    items = _list_store_items(_item_catalog_store, hotel_code)
    return ItemCatalogListResponse(items=items, total=len(items))


def import_item_catalog_from_excel(
    hotel_code: str,
    file_name: str,
    content: bytes,
) -> ItemCatalogImportResponse:
    suffix = Path(file_name).suffix.lower()
    if suffix not in SUPPORTED_ITEM_CATALOG_EXCEL_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="当前仅支持导入 .xlsx/.xlsm Excel 文件。",
        )

    total_rows, payload_rows, errors = _parse_item_catalog_excel_content(content)
    imported_items: list[ItemCatalogRead] = []
    items = _item_catalog_store.setdefault(hotel_code, [])

    for _, payload in payload_rows:
        existing_index = _find_item_catalog_index_by_name(hotel_code, payload.item_name)
        if existing_index is None:
            record = build_item_catalog_record(hotel_code, payload)
            items.append(record)
            imported_items.append(record)
            continue

        existing = items[existing_index]
        updated = ItemCatalogRecord(id=existing.id, hotel_code=hotel_code, **payload.model_dump())
        items[existing_index] = updated
        imported_items.append(updated)

    _persist_service_config_state()

    return ItemCatalogImportResponse(
        total_rows=total_rows,
        success_count=len(imported_items),
        failure_count=len(errors),
        imported_items=imported_items,
        errors=errors,
    )


def create_item_catalog_item(hotel_code: str, payload: ItemCatalogCreate) -> ItemCatalogRead:
    record = build_item_catalog_record(hotel_code, payload)
    _item_catalog_store.setdefault(hotel_code, []).append(record)
    _persist_service_config_state()
    return record


def update_item_catalog_item(hotel_code: str, item_id: str, payload: ItemCatalogUpdate) -> ItemCatalogRead:
    items = _item_catalog_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == item_id:
            updated = ItemCatalogRecord(id=item.id, hotel_code=hotel_code, **payload.model_dump())
            items[index] = updated
            _persist_service_config_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item catalog item not found.")


def delete_item_catalog_item(hotel_code: str, item_id: str) -> None:
    items = _item_catalog_store.get(hotel_code, [])
    filtered = [item for item in items if item.id != item_id]

    if len(filtered) == len(items):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item catalog item not found.")

    _item_catalog_store[hotel_code] = filtered
    _persist_service_config_state()


def get_retrieval_strategy_config(hotel_code: str) -> RetrievalStrategyConfigRead:
    existing = _retrieval_strategy_store.get(hotel_code)
    if existing is not None:
        return existing

    default_record = _default_retrieval_strategy_record(hotel_code)
    _retrieval_strategy_store[hotel_code] = default_record
    _persist_service_config_state()
    return default_record


def update_retrieval_strategy_config(
    hotel_code: str,
    payload: RetrievalStrategyConfigUpdate,
) -> RetrievalStrategyConfigRead:
    normalized_record = RetrievalStrategyConfigRead(
        hotel_code=hotel_code,
        focus_guard_enabled=payload.focus_guard_enabled,
        existence_consistency_guard_enabled=payload.existence_consistency_guard_enabled,
        object_alias_groups=_normalize_object_alias_groups(payload.object_alias_groups),
        object_group_labels=_normalize_object_group_labels(payload.object_group_labels),
        object_query_expansion_templates=_normalize_query_expansion_templates(
            payload.object_query_expansion_templates
        ),
        existence_query_markers=_normalize_string_list(payload.existence_query_markers),
        existence_negative_prefixes=_normalize_string_list(payload.existence_negative_prefixes),
        existence_positive_prefixes=_normalize_string_list(payload.existence_positive_prefixes),
        existence_positive_hints=_normalize_string_list(payload.existence_positive_hints),
        service_slot_follow_up_templates=_normalize_slot_prompt_templates(payload.service_slot_follow_up_templates),
        service_slot_clarify_templates=_normalize_slot_prompt_templates(payload.service_slot_clarify_templates),
    )
    _retrieval_strategy_store[hotel_code] = normalized_record
    _persist_service_config_state()
    return normalized_record
