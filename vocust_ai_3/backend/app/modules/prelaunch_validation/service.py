from __future__ import annotations

import csv
from datetime import UTC, datetime
from io import BytesIO
import json
import threading
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status
from openpyxl import Workbook, load_workbook

from app.modules.conversation.service import run_test_message
from app.modules.service_config.service import (
    list_intent_slot_bindings,
    list_item_catalog,
    list_slot_definitions,
)
from app.schemas.conversation import (
    BotQuestionType,
    ConversationIntentType,
    ConversationSource,
    TestMessageRequest,
    TestMessageResponse,
)
from app.schemas.prelaunch_validation import (
    BatchTestCaseResultRecord,
    BatchTestParseError,
    BatchTestTaskDetailRead,
    BatchTestTaskListResponse,
    BatchTestTaskRead,
    BatchTestTaskRecord,
    BatchTestTaskStatus,
    build_batch_test_task_record,
)
from app.schemas.service_config import SlotDefinitionRead
from app.storage.state_store import get_state_store, model_dump_jsonable

SUPPORTED_EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}
SUPPORTED_TEXT_SUFFIXES = {".txt", ".csv"}
SUPPORTED_SUFFIXES = SUPPORTED_EXCEL_SUFFIXES | SUPPORTED_TEXT_SUFFIXES
TEXT_DECODE_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5")
MAX_BATCH_CASES = 500
MAX_AUTO_COMPLETION_TURNS = 12

HEADER_ALIASES: dict[str, set[str]] = {
    "question": {"问题", "问题（必填）", "question", "query", "用户问题"},
    "expected_reply": {"正确回复答案", "正确答案", "expected_reply", "reply", "标准答案", "回复答案"},
    "expected_intent": {"正确命中意图", "expected_intent", "命中意图", "intent"},
    "expected_intent_type": {"正确命中意图类型", "expected_intent_type", "意图类型", "intent_type"},
    "expected_source": {"正确命中来源", "expected_source", "命中来源", "source"},
    "expected_slots": {"正确槽位", "expected_slots", "槽位", "slots"},
}

INTENT_TYPE_LABEL_MAP = {
    "咨询类": ConversationIntentType.CONSULTATION.value,
    "转接类": ConversationIntentType.TRANSFER.value,
    "服务类": ConversationIntentType.SERVICE.value,
    "转人工类": ConversationIntentType.MANUAL_HANDOFF.value,
    "闲聊类": ConversationIntentType.CHITCHAT.value,
    "兜底类": ConversationIntentType.FALLBACK.value,
}

SOURCE_LABEL_MAP = {
    "正式问答": ConversationSource.QA_PAIR.value,
    "文档草稿": ConversationSource.DOCUMENT_DRAFT.value,
    "RAG检索": ConversationSource.RAG.value,
    "服务引擎": ConversationSource.SERVICE_FSM.value,
    "主动转接规则": ConversationSource.TRANSFER_RULE.value,
    "闲聊引擎": ConversationSource.CHITCHAT.value,
    "兜底人工": ConversationSource.FALLBACK.value,
}

_batch_test_task_store: dict[str, list[BatchTestTaskRecord]] = {"demo-hotel": []}
_batch_test_case_result_store: dict[str, list[BatchTestCaseResultRecord]] = {}
_batch_test_parse_error_store: dict[str, list[BatchTestParseError]] = {}

_STATE_STORE = get_state_store()
_STATE_NAMESPACE = "prelaunch_validation"
_STATE_LOCK = threading.RLock()
_TASK_STORE_KEY = "batch_test_task_store"
_CASE_RESULT_STORE_KEY = "batch_test_case_result_store"
_PARSE_ERROR_STORE_KEY = "batch_test_parse_error_store"


def _hydrate_state() -> None:
    global _batch_test_task_store
    global _batch_test_case_result_store
    global _batch_test_parse_error_store

    raw_task_store = _STATE_STORE.load_json(_STATE_NAMESPACE, _TASK_STORE_KEY, default=None)
    if isinstance(raw_task_store, dict):
        loaded_task_store: dict[str, list[BatchTestTaskRecord]] = {}
        for hotel_code, items in raw_task_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed: list[BatchTestTaskRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed.append(BatchTestTaskRecord(**item))
                except Exception:
                    continue
            loaded_task_store[hotel_code] = parsed
        _batch_test_task_store = loaded_task_store

    raw_case_store = _STATE_STORE.load_json(_STATE_NAMESPACE, _CASE_RESULT_STORE_KEY, default=None)
    if isinstance(raw_case_store, dict):
        loaded_case_store: dict[str, list[BatchTestCaseResultRecord]] = {}
        for task_id, items in raw_case_store.items():
            if not isinstance(task_id, str) or not isinstance(items, list):
                continue
            parsed: list[BatchTestCaseResultRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed.append(BatchTestCaseResultRecord(**item))
                except Exception:
                    continue
            loaded_case_store[task_id] = parsed
        _batch_test_case_result_store = loaded_case_store

    raw_parse_store = _STATE_STORE.load_json(_STATE_NAMESPACE, _PARSE_ERROR_STORE_KEY, default=None)
    if isinstance(raw_parse_store, dict):
        loaded_parse_store: dict[str, list[BatchTestParseError]] = {}
        for task_id, items in raw_parse_store.items():
            if not isinstance(task_id, str) or not isinstance(items, list):
                continue
            parsed: list[BatchTestParseError] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed.append(BatchTestParseError(**item))
                except Exception:
                    continue
            loaded_parse_store[task_id] = parsed
        _batch_test_parse_error_store = loaded_parse_store


def _persist_state() -> None:
    with _STATE_LOCK:
        _STATE_STORE.save_json(_STATE_NAMESPACE, _TASK_STORE_KEY, model_dump_jsonable(_batch_test_task_store))
        _STATE_STORE.save_json(
            _STATE_NAMESPACE, _CASE_RESULT_STORE_KEY, model_dump_jsonable(_batch_test_case_result_store)
        )
        _STATE_STORE.save_json(
            _STATE_NAMESPACE, _PARSE_ERROR_STORE_KEY, model_dump_jsonable(_batch_test_parse_error_store)
        )


_hydrate_state()

_NORMALIZED_HEADER_ALIASES = {
    key: {alias.strip().casefold() for alias in aliases if alias.strip()}
    for key, aliases in HEADER_ALIASES.items()
}


def _normalize_text(value: str | None) -> str:
    return (value or "").strip().casefold()


def _decode_text(content: bytes) -> str:
    for encoding in TEXT_DECODE_ENCODINGS:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="ignore")


def _normalize_cell_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _map_headers(header_values: list[str]) -> dict[int, str]:
    mapped: dict[int, str] = {}
    for index, raw_value in enumerate(header_values):
        normalized = _normalize_text(raw_value)
        if not normalized:
            continue
        for canonical_key, aliases in _NORMALIZED_HEADER_ALIASES.items():
            if normalized in aliases:
                mapped[index] = canonical_key
                break
    return mapped


def _parse_expected_slots_text(value: str, row_number: int) -> dict[str, Any]:
    raw = value.strip()
    if not raw:
        return {}

    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"第 {row_number} 行“正确槽位”不是合法 JSON：{exc}",
            ) from exc
        if not isinstance(parsed, dict):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"第 {row_number} 行“正确槽位”需为 JSON 对象。",
            )
        return parsed

    slot_map: dict[str, Any] = {}
    parts = [item.strip() for item in raw.replace("；", ";").replace("，", ",").split(";")]
    for part in parts:
        if not part:
            continue
        segments = [item.strip() for item in part.split(",") if item.strip()]
        for segment in segments:
            if "=" in segment:
                key, slot_value = segment.split("=", 1)
            elif ":" in segment:
                key, slot_value = segment.split(":", 1)
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"第 {row_number} 行“正确槽位”格式错误，请使用 JSON 或 key=value。",
                )
            normalized_key = key.strip()
            if normalized_key:
                slot_map[normalized_key] = slot_value.strip()
    return slot_map


def _normalize_expected_intent_type(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    mapped = INTENT_TYPE_LABEL_MAP.get(text)
    return mapped or text.casefold()


def _normalize_expected_source(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    mapped = SOURCE_LABEL_MAP.get(text)
    return mapped or text.casefold()


def _parse_row_case(
    *,
    row_number: int,
    field_values: dict[str, str],
    parse_errors: list[BatchTestParseError],
) -> dict[str, Any] | None:
    question = field_values.get("question", "").strip()
    if not question:
        if any(value.strip() for value in field_values.values()):
            parse_errors.append(BatchTestParseError(row_number=row_number, message="问题不能为空。"))
        return None

    expected_slots: dict[str, Any] | None = None
    expected_slots_raw = field_values.get("expected_slots", "").strip()
    if expected_slots_raw:
        try:
            expected_slots = _parse_expected_slots_text(expected_slots_raw, row_number)
        except HTTPException as exc:
            parse_errors.append(BatchTestParseError(row_number=row_number, message=str(exc.detail)))
            return None

    expected_reply = field_values.get("expected_reply", "").strip() or None
    expected_intent = field_values.get("expected_intent", "").strip() or None
    expected_intent_type = _normalize_expected_intent_type(field_values.get("expected_intent_type"))
    expected_source = _normalize_expected_source(field_values.get("expected_source"))

    return {
        "row_number": row_number,
        "question": question,
        "expected_reply": expected_reply,
        "expected_intent": expected_intent,
        "expected_intent_type": expected_intent_type,
        "expected_source": expected_source,
        "expected_slots": expected_slots,
    }


def _parse_cases_from_excel(content: bytes) -> tuple[list[dict[str, Any]], list[BatchTestParseError]]:
    workbook = load_workbook(filename=BytesIO(content), data_only=True)
    worksheet = workbook.active

    rows = list(worksheet.iter_rows(values_only=True))
    if not rows:
        return [], [BatchTestParseError(row_number=1, message="Excel 文件为空。")]

    first_row = [_normalize_cell_text(item) for item in rows[0]]
    header_map = _map_headers(first_row)
    has_header = "question" in header_map.values()

    if not has_header:
        header_map = {0: "question"}

    parsed_cases: list[dict[str, Any]] = []
    parse_errors: list[BatchTestParseError] = []

    start_index = 1 if has_header else 0
    for row_offset, raw_row in enumerate(rows[start_index:], start=start_index + 1):
        values = [_normalize_cell_text(item) for item in raw_row]
        field_values: dict[str, str] = {}
        for column_index, field_key in header_map.items():
            field_values[field_key] = values[column_index] if column_index < len(values) else ""

        parsed = _parse_row_case(row_number=row_offset, field_values=field_values, parse_errors=parse_errors)
        if parsed is not None:
            parsed_cases.append(parsed)

    return parsed_cases, parse_errors


def _parse_cases_from_text(content: bytes) -> tuple[list[dict[str, Any]], list[BatchTestParseError]]:
    text = _decode_text(content)
    lines_with_number = [
        (line_number, line.rstrip("\n\r"))
        for line_number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    if not lines_with_number:
        return [], [BatchTestParseError(row_number=1, message="文本文件为空。")]

    first_line = lines_with_number[0][1]
    delimiter = "\t" if "\t" in first_line else ("," if "," in first_line else None)

    parsed_cases: list[dict[str, Any]] = []
    parse_errors: list[BatchTestParseError] = []

    if delimiter:
        header_tokens = [token.strip() for token in first_line.split(delimiter)]
        header_map = _map_headers(header_tokens)
        if "question" in header_map.values():
            for row_number, line in lines_with_number[1:]:
                tokens = [token.strip() for token in line.split(delimiter)]
                field_values: dict[str, str] = {}
                for column_index, field_key in header_map.items():
                    field_values[field_key] = tokens[column_index] if column_index < len(tokens) else ""
                parsed = _parse_row_case(row_number=row_number, field_values=field_values, parse_errors=parse_errors)
                if parsed is not None:
                    parsed_cases.append(parsed)
            return parsed_cases, parse_errors

    normalized_first_line = _normalize_text(first_line)
    if normalized_first_line in _NORMALIZED_HEADER_ALIASES["question"]:
        content_lines = lines_with_number[1:]
    else:
        content_lines = lines_with_number

    for row_number, line in content_lines:
        parsed = _parse_row_case(
            row_number=row_number,
            field_values={"question": line},
            parse_errors=parse_errors,
        )
        if parsed is not None:
            parsed_cases.append(parsed)

    return parsed_cases, parse_errors


def _parse_batch_cases(file_name: str, content: bytes) -> tuple[list[dict[str, Any]], list[BatchTestParseError]]:
    suffix = f".{file_name.rsplit('.', 1)[-1].lower()}" if "." in file_name else ""
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="仅支持导入 .xlsx/.xlsm/.xltx/.xltm/.txt/.csv 文件。",
        )

    if suffix in SUPPORTED_EXCEL_SUFFIXES:
        return _parse_cases_from_excel(content)
    return _parse_cases_from_text(content)


def _to_comparable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_comparable(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, list):
        return [_to_comparable(item) for item in value]
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def _compare_optional_text(expected: str | None, actual: str | None) -> bool | None:
    if expected is None:
        return None
    return expected.strip() == (actual or "").strip()


def _compare_optional_slots(expected: dict[str, Any] | None, actual: dict[str, Any]) -> bool | None:
    if expected is None:
        return None
    return _to_comparable(expected) == _to_comparable(actual)


class _AutoFillContext:
    def __init__(self, hotel_code: str) -> None:
        slot_items = list_slot_definitions(hotel_code).items
        binding_items = list_intent_slot_bindings(hotel_code).items
        item_catalog_items = list_item_catalog(hotel_code).items

        self._global_slot_by_key: dict[str, SlotDefinitionRead] = {
            slot.slot_key: slot for slot in slot_items if slot.slot_key
        }
        self._slot_by_id: dict[str, SlotDefinitionRead] = {slot.id: slot for slot in slot_items}
        self._intent_slot_map: dict[str, dict[str, SlotDefinitionRead]] = {}
        for binding in binding_items:
            slot = self._slot_by_id.get(binding.slot_id)
            if slot is None:
                continue
            intent_slots = self._intent_slot_map.setdefault(binding.service_intent_id, {})
            intent_slots[slot.slot_key] = slot
        self._default_item_name = item_catalog_items[0].item_name if item_catalog_items else "纯净水"

    def get_slot_definition(self, intent_id: str | None, slot_key: str) -> SlotDefinitionRead | None:
        if intent_id:
            intent_slots = self._intent_slot_map.get(intent_id)
            if intent_slots and slot_key in intent_slots:
                return intent_slots[slot_key]
        return self._global_slot_by_key.get(slot_key)

    def build_slot_value(self, intent_id: str | None, slot_key: str) -> str:
        slot = self.get_slot_definition(intent_id, slot_key)
        if slot_key in {"item_name", "items"}:
            return self._default_item_name
        if slot_key in {"quantity", "guest_count", "passenger_count", "bed_count", "luggage_count", "card_count"}:
            return "1"
        if slot_key in {"allow_entry"}:
            return "可以"
        if slot_key in {"target_room_number"}:
            return "1208"
        if slot_key in {"contact_phone"}:
            return "13800138000"
        if slot_key in {"car_plate_number"}:
            return "沪A12345"
        if slot_key in {"delivery_time", "request_time", "checkout_time", "wakeup_time"}:
            return "现在"
        if slot_key in {"placement_location", "pickup_location", "dropoff_location", "destination"}:
            return "房门口"

        if slot is not None:
            if slot.enum_options:
                return str(slot.enum_options[0]).strip()
            if slot.default_value:
                return str(slot.default_value).strip()
            if slot.slot_type == "number":
                return "1"
            if slot.slot_type == "boolean":
                return "是"
            if slot.slot_type == "datetime":
                return "现在"
            if slot.slot_type == "location_text":
                return "房门口"

        return "测试信息"


def _next_auto_user_message(response: TestMessageResponse, auto_fill_ctx: _AutoFillContext) -> str | None:
    session = response.session
    debug = response.debug
    question_type = session.last_bot_question_type

    if question_type == BotQuestionType.CONFIRMATION:
        return "确认"
    if question_type == BotQuestionType.MORE_HELP:
        return "没有其他了"
    if question_type == BotQuestionType.POST_COMPLETION_CLARIFY:
        return "没有其他了"

    if session.current_intent_type != ConversationIntentType.SERVICE:
        return None

    target_slot_key = debug.slot_prompt_slot_key or (session.missing_slots[0] if session.missing_slots else None)
    if not target_slot_key:
        return None
    return auto_fill_ctx.build_slot_value(session.current_service_intent_id, target_slot_key)


def _execute_case_with_auto_completion(
    hotel_code: str,
    question: str,
    auto_fill_ctx: _AutoFillContext,
) -> tuple[TestMessageResponse, int]:
    session_id: str | None = None
    current_message = question
    auto_completed_turns = 0
    latest_response: TestMessageResponse | None = None

    for _ in range(MAX_AUTO_COMPLETION_TURNS):
        response = run_test_message(
            hotel_code,
            TestMessageRequest(session_id=session_id, user_message=current_message),
        )
        latest_response = response
        session_id = response.session.id
        next_message = _next_auto_user_message(response, auto_fill_ctx)
        if not next_message:
            break
        current_message = next_message
        auto_completed_turns += 1

    if latest_response is None:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="批量测试执行失败。")
    return latest_response, auto_completed_turns


def _build_case_result_record(
    *,
    task_id: str,
    parsed_case: dict[str, Any],
    response: TestMessageResponse | None,
    auto_completed_turns: int,
    error_message: str | None = None,
) -> BatchTestCaseResultRecord:
    actual_reply = response.assistant_message if response else None
    actual_intent = response.debug.matched_intent if response else None
    actual_intent_type = response.debug.matched_intent_type if response else None
    actual_source = response.debug.source if response else None
    actual_slots = response.session.slot_values if response else {}
    actual_missing_slots = response.session.missing_slots if response else []
    session_id = response.session.id if response else None
    turn_count = response.session.turn_count if response else 0

    expected_reply = parsed_case.get("expected_reply")
    expected_intent = parsed_case.get("expected_intent")
    expected_intent_type = parsed_case.get("expected_intent_type")
    expected_source = parsed_case.get("expected_source")
    expected_slots = parsed_case.get("expected_slots")

    if error_message is not None:
        reply_match = None
        intent_match = None
        intent_type_match = None
        source_match = None
        slots_match = None
        overall_match = False
    else:
        reply_match = _compare_optional_text(expected_reply, actual_reply)
        intent_match = _compare_optional_text(expected_intent, actual_intent)
        intent_type_match = _compare_optional_text(expected_intent_type, actual_intent_type.value if actual_intent_type else None)
        source_match = _compare_optional_text(expected_source, actual_source.value if actual_source else None)
        slots_match = _compare_optional_slots(expected_slots, actual_slots)

        judged_items = [
            item
            for item in [reply_match, intent_match, intent_type_match, source_match, slots_match]
            if item is not None
        ]
        overall_match = all(judged_items) if judged_items else None

    return BatchTestCaseResultRecord(
        id=str(uuid4()),
        task_id=task_id,
        row_number=parsed_case["row_number"],
        question=parsed_case["question"],
        expected_reply=expected_reply,
        expected_intent=expected_intent,
        expected_intent_type=expected_intent_type,
        expected_source=expected_source,
        expected_slots=expected_slots,
        actual_reply=actual_reply,
        actual_intent=actual_intent,
        actual_intent_type=actual_intent_type,
        actual_source=actual_source,
        actual_slots=actual_slots,
        actual_missing_slots=actual_missing_slots,
        session_id=session_id,
        turn_count=turn_count,
        auto_completed_turns=auto_completed_turns,
        reply_match=reply_match,
        intent_match=intent_match,
        intent_type_match=intent_type_match,
        source_match=source_match,
        slots_match=slots_match,
        overall_match=overall_match,
        error_message=error_message,
        created_at=datetime.now(UTC),
    )


def _find_task(hotel_code: str, task_id: str) -> BatchTestTaskRecord:
    items = _batch_test_task_store.get(hotel_code, [])
    for item in items:
        if item.id == task_id:
            return item
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="批量测试任务不存在。")


async def upload_and_run_batch_test(
    hotel_code: str,
    file: UploadFile,
) -> BatchTestTaskDetailRead:
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="文件名不能为空。")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="上传文件为空。")

    parsed_cases, parse_errors = _parse_batch_cases(file.filename, content)
    if not parsed_cases and parse_errors:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="；".join(f"第{item.row_number}行：{item.message}" for item in parse_errors[:10]),
        )

    if len(parsed_cases) > MAX_BATCH_CASES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"单次最多支持 {MAX_BATCH_CASES} 条批量测试，请拆分后重试。",
        )

    task = build_batch_test_task_record(
        hotel_code,
        file_name=file.filename,
        total_cases=len(parsed_cases),
        parse_error_count=len(parse_errors),
    )
    _batch_test_task_store.setdefault(hotel_code, []).append(task)
    _batch_test_parse_error_store[task.id] = parse_errors

    auto_fill_ctx = _AutoFillContext(hotel_code)
    case_results: list[BatchTestCaseResultRecord] = []
    for parsed_case in parsed_cases:
        try:
            response, auto_completed_turns = _execute_case_with_auto_completion(
                hotel_code,
                parsed_case["question"],
                auto_fill_ctx,
            )
            result_record = _build_case_result_record(
                task_id=task.id,
                parsed_case=parsed_case,
                response=response,
                auto_completed_turns=auto_completed_turns,
            )
        except Exception as exc:
            result_record = _build_case_result_record(
                task_id=task.id,
                parsed_case=parsed_case,
                response=None,
                auto_completed_turns=0,
                error_message=str(exc),
            )
        case_results.append(result_record)

    passed_cases = sum(1 for item in case_results if item.overall_match is True)
    failed_cases = sum(1 for item in case_results if item.overall_match is False)
    unjudged_cases = sum(1 for item in case_results if item.overall_match is None)

    task_items = _batch_test_task_store.get(hotel_code, [])
    for index, item in enumerate(task_items):
        if item.id != task.id:
            continue
        task_items[index] = item.model_copy(
            update={
                "status": BatchTestTaskStatus.COMPLETED,
                "executed_cases": len(case_results),
                "passed_cases": passed_cases,
                "failed_cases": failed_cases,
                "unjudged_cases": unjudged_cases,
                "completed_at": datetime.now(UTC),
            }
        )
        break

    _batch_test_case_result_store[task.id] = case_results
    _persist_state()
    return get_batch_test_task_detail(hotel_code, task.id)


def list_batch_test_tasks(hotel_code: str) -> BatchTestTaskListResponse:
    items = sorted(_batch_test_task_store.get(hotel_code, []), key=lambda item: item.created_at, reverse=True)
    return BatchTestTaskListResponse(items=items, total=len(items))


def get_batch_test_task_detail(hotel_code: str, task_id: str) -> BatchTestTaskDetailRead:
    task = _find_task(hotel_code, task_id)
    parse_errors = _batch_test_parse_error_store.get(task_id, [])
    case_results = _batch_test_case_result_store.get(task_id, [])
    return BatchTestTaskDetailRead(
        **task.model_dump(),
        parse_errors=parse_errors,
        case_results=case_results,
    )


def export_batch_test_task_result(hotel_code: str, task_id: str) -> tuple[str, bytes]:
    detail = get_batch_test_task_detail(hotel_code, task_id)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "批量测试结果"

    sheet.append(["任务ID", detail.id])
    sheet.append(["文件名", detail.file_name])
    sheet.append(["任务状态", detail.status.value])
    sheet.append(["总用例", detail.total_cases])
    sheet.append(["已执行", detail.executed_cases])
    sheet.append(["通过", detail.passed_cases])
    sheet.append(["失败", detail.failed_cases])
    sheet.append(["未判定", detail.unjudged_cases])
    sheet.append(["解析错误数", detail.parse_error_count])
    sheet.append([])

    sheet.append(
        [
            "行号",
            "问题",
            "期望回复",
            "实际回复",
            "回复一致",
            "期望意图",
            "实际意图",
            "意图一致",
            "期望意图类型",
            "实际意图类型",
            "意图类型一致",
            "期望来源",
            "实际来源",
            "来源一致",
            "期望槽位",
            "实际槽位",
            "槽位一致",
            "总体判定",
            "自动补槽轮次",
            "会话ID",
            "错误信息",
        ]
    )

    for item in detail.case_results:
        sheet.append(
            [
                item.row_number,
                item.question,
                item.expected_reply or "",
                item.actual_reply or "",
                "" if item.reply_match is None else ("是" if item.reply_match else "否"),
                item.expected_intent or "",
                item.actual_intent or "",
                "" if item.intent_match is None else ("是" if item.intent_match else "否"),
                item.expected_intent_type or "",
                item.actual_intent_type.value if item.actual_intent_type else "",
                "" if item.intent_type_match is None else ("是" if item.intent_type_match else "否"),
                item.expected_source or "",
                item.actual_source.value if item.actual_source else "",
                "" if item.source_match is None else ("是" if item.source_match else "否"),
                json.dumps(item.expected_slots, ensure_ascii=False) if item.expected_slots is not None else "",
                json.dumps(item.actual_slots, ensure_ascii=False),
                "" if item.slots_match is None else ("是" if item.slots_match else "否"),
                "" if item.overall_match is None else ("通过" if item.overall_match else "失败"),
                item.auto_completed_turns,
                item.session_id or "",
                item.error_message or "",
            ]
        )

    if detail.parse_errors:
        error_sheet = workbook.create_sheet("解析错误")
        error_sheet.append(["行号", "错误原因"])
        for item in detail.parse_errors:
            error_sheet.append([item.row_number, item.message])

    output = BytesIO()
    workbook.save(output)
    file_name = f"batch-test-result-{task_id}.xlsx"
    return file_name, output.getvalue()

