from datetime import datetime, timezone
from io import BytesIO
from uuid import uuid4

from fastapi.testclient import TestClient
from openpyxl import load_workbook
import pytest

from app.main import app
from app.modules.prelaunch_validation import service as prelaunch_service
from app.schemas.conversation import (
    BotQuestionType,
    ConversationDebugInfo,
    ConversationIntentType,
    ConversationSessionRead,
    ConversationSource,
    ConversationStatus,
    ConversationTurnRead,
    ServiceDialogueState,
    TestMessageRequest as ConversationTestMessageRequest,
    TestMessageResponse as ConversationTestMessageResponse,
)

client = TestClient(app)


def auth_headers(hotel_code: str = "demo-hotel") -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}", "X-Hotel-Code": hotel_code}


@pytest.fixture(autouse=True)
def reset_batch_test_state(monkeypatch: pytest.MonkeyPatch) -> None:
    prelaunch_service._batch_test_task_store.clear()
    prelaunch_service._batch_test_case_result_store.clear()
    prelaunch_service._batch_test_parse_error_store.clear()
    monkeypatch.setattr(prelaunch_service, "_persist_state", lambda: None)


def _build_test_message_response(
    request: ConversationTestMessageRequest,
    *,
    assistant_message: str,
    matched_intent: str,
    intent_type: ConversationIntentType,
    source: ConversationSource,
    slot_values: dict[str, str] | None = None,
    missing_slots: list[str] | None = None,
    slot_prompt_slot_key: str | None = None,
    question_type: BotQuestionType = BotQuestionType.NONE,
    service_intent_id: str | None = None,
    service_intent_name: str | None = None,
    session_id: str | None = None,
    turn_count: int = 1,
) -> ConversationTestMessageResponse:
    now = datetime.now(timezone.utc)
    resolved_session_id = request.session_id or session_id or str(uuid4())
    resolved_slot_values = slot_values or {}
    resolved_missing_slots = missing_slots or []
    service_state = ServiceDialogueState.SLOT_FILLING if resolved_missing_slots else ServiceDialogueState.COMPLETED

    session = ConversationSessionRead(
        id=resolved_session_id,
        hotel_code="demo-hotel",
        status=ConversationStatus.ACTIVE,
        current_intent=matched_intent,
        current_intent_type=intent_type,
        dialogue_state=service_state,
        last_source=source,
        current_service_intent_id=service_intent_id,
        current_service_intent_name=service_intent_name,
        slot_values=resolved_slot_values,
        missing_slots=resolved_missing_slots,
        queued_intents=[],
        last_bot_question_type=question_type,
        clarification_reason=None,
        last_simulated_action=None,
        semantic_memory_summary=None,
        pending_action=None,
        last_user_message=request.user_message,
        last_assistant_message=assistant_message,
        turn_count=turn_count,
        created_at=now,
        updated_at=now,
    )
    turn = ConversationTurnRead(
        id=str(uuid4()),
        session_id=resolved_session_id,
        user_message=request.user_message,
        assistant_message=assistant_message,
        matched_intent=matched_intent,
        matched_intent_type=intent_type,
        source=source,
        knowledge_id=None,
        knowledge_name=None,
        confidence=0.98,
        service_state=service_state,
        slot_values=resolved_slot_values,
        missing_slots=resolved_missing_slots,
        clarification_reason=None,
        simulated_action=None,
        reply_strategy="test_strategy",
        fallback_reason=None,
        llm_provider=None,
        llm_model=None,
        llm_error=None,
        slot_prompt_source="slot_definition" if slot_prompt_slot_key else None,
        slot_prompt_slot_key=slot_prompt_slot_key,
        slot_prompt_type="required" if slot_prompt_slot_key else None,
        knowledge_evidences=[],
        created_at=now,
    )
    debug = ConversationDebugInfo(
        matched_intent=matched_intent,
        matched_intent_type=intent_type,
        source=source,
        matched_question=None,
        knowledge_id=None,
        knowledge_name=None,
        confidence=0.98,
        reply_strategy="test_strategy",
        fallback_reason=None,
        llm_provider=None,
        llm_model=None,
        llm_error=None,
        service_state=service_state,
        current_service_intent_id=service_intent_id,
        current_service_intent_name=service_intent_name,
        collected_slots=resolved_slot_values,
        missing_slots=resolved_missing_slots,
        queued_intents=[],
        clarification_reason=None,
        slot_prompt_source="slot_definition" if slot_prompt_slot_key else None,
        slot_prompt_slot_key=slot_prompt_slot_key,
        slot_prompt_type="required" if slot_prompt_slot_key else None,
        simulated_action=None,
        knowledge_evidences=[],
    )
    return ConversationTestMessageResponse(
        session=session,
        turn=turn,
        assistant_message=assistant_message,
        debug=debug,
    )


def test_upload_batch_questions_only_txt_success() -> None:
    response = client.post(
        "/api/v1/prelaunch-validation/tasks/upload-run",
        headers=auth_headers(),
        files={
            "file": (
                "batch-cases.txt",
                "酒店几点退房？\n可以送两瓶水吗？\n",
                "text/plain",
            )
        },
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["total_cases"] == 2
    assert payload["executed_cases"] == 2
    assert payload["parse_error_count"] == 0
    assert len(payload["case_results"]) == 2
    assert payload["case_results"][0]["overall_match"] is None
    assert payload["case_results"][0]["actual_reply"]


def test_upload_batch_cases_with_expected_fields_and_exact_judging(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_test_message(
        _hotel_code: str, request: ConversationTestMessageRequest
    ) -> ConversationTestMessageResponse:
        return _build_test_message_response(
            request,
            assistant_message="早餐在二楼，7点开始。",
            matched_intent="咨询-早餐",
            intent_type=ConversationIntentType.CONSULTATION,
            source=ConversationSource.QA_PAIR,
            slot_values={"location": "二楼"},
        )

    monkeypatch.setattr(prelaunch_service, "run_test_message", fake_run_test_message)

    response = client.post(
        "/api/v1/prelaunch-validation/tasks/upload-run",
        headers=auth_headers(),
        files={
            "file": (
                "batch-cases.csv",
                (
                    "问题,正确回复答案,正确命中意图,正确命中意图类型,正确命中来源,正确槽位\n"
                    "早餐在哪,早餐在二楼，7点开始。,咨询-早餐,咨询类,正式问答,{\"location\":\"二楼\"}\n"
                    "早餐在哪,早餐在二楼，7点开始。,咨询-早餐,咨询类,正式问答,{\"location\":\"三楼\"}\n"
                ),
                "text/csv",
            )
        },
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["passed_cases"] == 1
    assert payload["failed_cases"] == 1
    assert payload["unjudged_cases"] == 0

    first_case = payload["case_results"][0]
    second_case = payload["case_results"][1]
    assert first_case["reply_match"] is True
    assert first_case["intent_match"] is True
    assert first_case["intent_type_match"] is True
    assert first_case["source_match"] is True
    assert first_case["slots_match"] is True
    assert first_case["overall_match"] is True
    assert second_case["slots_match"] is False
    assert second_case["overall_match"] is False


def test_batch_service_case_auto_completes_missing_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    call_messages: list[str] = []
    fixed_session_id = "batch-service-session-id"

    def fake_run_test_message(
        _hotel_code: str, request: ConversationTestMessageRequest
    ) -> ConversationTestMessageResponse:
        call_messages.append(request.user_message)
        if request.session_id is None:
            return _build_test_message_response(
                request,
                assistant_message="请问您需要几瓶？",
                matched_intent="送物",
                intent_type=ConversationIntentType.SERVICE,
                source=ConversationSource.SERVICE_FSM,
                session_id=fixed_session_id,
                slot_values={"item_name": "纯净水"},
                missing_slots=["quantity"],
                slot_prompt_slot_key="quantity",
                question_type=BotQuestionType.SLOT_FOLLOW_UP,
                service_intent_id="service_delivery",
                service_intent_name="送物",
                turn_count=1,
            )
        return _build_test_message_response(
            request,
            assistant_message="好的，已为您安排1瓶纯净水。",
            matched_intent="送物",
            intent_type=ConversationIntentType.SERVICE,
            source=ConversationSource.SERVICE_FSM,
            session_id=fixed_session_id,
            slot_values={"item_name": "纯净水", "quantity": "1"},
            missing_slots=[],
            question_type=BotQuestionType.NONE,
            service_intent_id="service_delivery",
            service_intent_name="送物",
            turn_count=2,
        )

    monkeypatch.setattr(prelaunch_service, "run_test_message", fake_run_test_message)

    response = client.post(
        "/api/v1/prelaunch-validation/tasks/upload-run",
        headers=auth_headers(),
        files={
                "file": (
                    "service-cases.csv",
                    "问题,正确槽位\n送水,item_name=纯净水;quantity=1\n",
                    "text/csv",
                )
            },
        )
    assert response.status_code == 201
    payload = response.json()
    case_result = payload["case_results"][0]
    assert len(call_messages) == 2
    assert call_messages[0] == "送水"
    assert call_messages[1] == "1"
    assert case_result["auto_completed_turns"] == 1
    assert case_result["slots_match"] is True
    assert case_result["overall_match"] is True
    assert case_result["actual_slots"]["quantity"] == "1"


def test_export_batch_result_returns_xlsx_file() -> None:
    upload_response = client.post(
        "/api/v1/prelaunch-validation/tasks/upload-run",
        headers=auth_headers(),
        files={
            "file": (
                "batch-cases.txt",
                "酒店有健身房吗？\n",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    task_id = upload_response.json()["id"]

    export_response = client.get(
        f"/api/v1/prelaunch-validation/tasks/{task_id}/export",
        headers=auth_headers(),
    )
    assert export_response.status_code == 200
    assert (
        export_response.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert "attachment; filename*=UTF-8''batch-test-result-" in export_response.headers["content-disposition"]

    workbook = load_workbook(filename=BytesIO(export_response.content))
    assert "批量测试结果" in workbook.sheetnames
    sheet = workbook["批量测试结果"]
    assert sheet["A1"].value == "任务ID"
    assert sheet["A2"].value == "文件名"
