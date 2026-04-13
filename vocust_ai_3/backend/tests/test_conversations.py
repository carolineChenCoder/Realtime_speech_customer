import copy
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
import pytest
from types import SimpleNamespace

from app.modules.conversation import service as conversation_service
from app.modules.knowledge import service as knowledge_service
from app.modules.service_config import service as service_config
from app.services.llm_gateway import ConsultationRAGResult, ConsultationRewriteResult
from app.main import app

client = TestClient(app)

BASE_QA_ITEMS = copy.deepcopy(knowledge_service._qa_store.get("demo-hotel", []))
BASE_SERVICE_INTENTS = copy.deepcopy(service_config._service_intent_store.get("demo-hotel", []))
BASE_SLOT_DEFINITIONS = copy.deepcopy(service_config._slot_definition_store.get("demo-hotel", []))
BASE_INTENT_SLOT_BINDINGS = copy.deepcopy(service_config._intent_slot_binding_store.get("demo-hotel", []))
BASE_ITEM_CATALOG = copy.deepcopy(service_config._item_catalog_store.get("demo-hotel", []))
BASE_RETRIEVAL_STRATEGY = copy.deepcopy(service_config._retrieval_strategy_store.get("demo-hotel"))


@pytest.fixture(autouse=True)
def reset_demo_hotel_state() -> None:
    knowledge_service._qa_store["demo-hotel"] = copy.deepcopy(BASE_QA_ITEMS)
    knowledge_service._document_store["demo-hotel"] = []
    knowledge_service._draft_store["demo-hotel"] = []
    knowledge_service._document_chunk_store["demo-hotel"] = []
    knowledge_service._document_chunk_vector_store["demo-hotel"] = {}
    knowledge_service._document_chunk_embedding_store["demo-hotel"] = {}
    knowledge_service._document_chunk_fact_store["demo-hotel"] = {}
    knowledge_service._document_chunk_topic_store["demo-hotel"] = {}
    knowledge_service._document_chunk_auto_tag_store["demo-hotel"] = {}
    knowledge_service._document_chunk_llm_tag_store["demo-hotel"] = {}
    knowledge_service._document_chunk_manual_tag_store["demo-hotel"] = {}
    knowledge_service._document_chunk_index_version_store["demo-hotel"] = {}
    knowledge_service._document_chunk_index_signature_store["demo-hotel"] = {}
    knowledge_service._document_content_override_store["demo-hotel"] = {}

    conversation_service._session_store["demo-hotel"] = []
    conversation_service._turn_store.clear()
    service_config._service_intent_store["demo-hotel"] = copy.deepcopy(BASE_SERVICE_INTENTS)
    service_config._slot_definition_store["demo-hotel"] = copy.deepcopy(BASE_SLOT_DEFINITIONS)
    service_config._intent_slot_binding_store["demo-hotel"] = copy.deepcopy(BASE_INTENT_SLOT_BINDINGS)
    service_config._item_catalog_store["demo-hotel"] = copy.deepcopy(BASE_ITEM_CATALOG)
    if BASE_RETRIEVAL_STRATEGY is not None:
        service_config._retrieval_strategy_store["demo-hotel"] = copy.deepcopy(BASE_RETRIEVAL_STRATEGY)



def auth_headers() -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}", "X-Hotel-Code": "demo-hotel"}


def test_run_consultation_test_message_and_query_conversation_detail() -> None:
    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "wifi密码是多少"},
    )

    assert response.status_code == 200
    payload = response.json()
    session_id = payload["session"]["id"]

    assert payload["debug"]["matched_intent"] == "consultation"
    assert payload["debug"]["matched_intent_type"] == "consultation"
    assert payload["debug"]["source"] == "qa_pair"
    assert payload["debug"]["knowledge_evidences"]
    assert payload["debug"]["knowledge_evidences"][0]["source"] == "qa_pair"
    assert payload["assistant_message"]

    list_response = client.get("/api/v1/conversations", headers=auth_headers())
    assert list_response.status_code == 200
    assert list_response.json()["total"] >= 1
    assert list_response.json()["page"] == 1
    assert list_response.json()["page_size"] == 20

    detail_response = client.get(f"/api/v1/conversations/{session_id}", headers=auth_headers())
    assert detail_response.status_code == 200
    assert detail_response.json()["turn_count"] >= 1
    assert detail_response.json()["turns"][0]["user_message"] == "wifi密码是多少"


def test_list_conversations_supports_pagination_and_search() -> None:
    headers = auth_headers()
    unique_phrase = "会话分页搜索唯一词-abc123"

    for user_message in [
        "wifi密码是多少",
        "给我送两瓶水",
        "我要转人工",
        unique_phrase,
    ]:
        response = client.post(
            "/api/v1/conversations/test",
            headers=headers,
            json={"user_message": user_message},
        )
        assert response.status_code == 200

    first_page = client.get(
        "/api/v1/conversations",
        headers=headers,
        params={"page": 1, "page_size": 2},
    )
    assert first_page.status_code == 200
    first_payload = first_page.json()
    assert first_payload["total"] >= 4
    assert first_payload["page"] == 1
    assert first_payload["page_size"] == 2
    assert first_payload["total_pages"] >= 2
    assert first_payload["has_more"] is True
    assert len(first_payload["items"]) == 2

    second_page = client.get(
        "/api/v1/conversations",
        headers=headers,
        params={"page": 2, "page_size": 2},
    )
    assert second_page.status_code == 200
    second_payload = second_page.json()
    assert second_payload["page"] == 2
    assert second_payload["page_size"] == 2
    assert len(second_payload["items"]) >= 1
    assert first_payload["items"][0]["id"] != second_payload["items"][0]["id"]

    search_response = client.get(
        "/api/v1/conversations",
        headers=headers,
        params={"search": unique_phrase},
    )
    assert search_response.status_code == 200
    search_payload = search_response.json()
    assert search_payload["total"] == 1
    assert len(search_payload["items"]) == 1
    assert unique_phrase in (search_payload["items"][0]["last_user_message"] or "")


def test_list_conversations_supports_intent_and_source_filters() -> None:
    headers = auth_headers()

    response = client.post(
        "/api/v1/conversations/test",
        headers=headers,
        json={"user_message": "请帮我送两瓶纯净水"},
    )
    assert response.status_code == 200
    payload = response.json()
    session_id = payload["session"]["id"]
    intent_type = payload["session"]["current_intent_type"]
    source = payload["session"]["last_source"]

    filter_by_intent = client.get(
        "/api/v1/conversations",
        headers=headers,
        params={"intent_type": intent_type},
    )
    assert filter_by_intent.status_code == 200
    intent_items = filter_by_intent.json()["items"]
    assert any(item["id"] == session_id for item in intent_items)

    filter_by_source = client.get(
        "/api/v1/conversations",
        headers=headers,
        params={"source": source},
    )
    assert filter_by_source.status_code == 200
    source_items = filter_by_source.json()["items"]
    assert any(item["id"] == session_id for item in source_items)


def test_short_wifi_query_hits_qa_with_expansion() -> None:
    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "Wi-Fi"},
    )

    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "consultation"
    assert payload["debug"]["source"] == "qa_pair"
    assert "Hotel-Guest" in payload["assistant_message"]
    assert "12345678" in payload["assistant_message"]


def test_wifi_question_with_hyphen_and_definition_style_hits_qa() -> None:
    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "Wi-Fi是什么"},
    )

    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "consultation"
    assert payload["debug"]["source"] == "qa_pair"
    assert "Hotel-Guest" in payload["assistant_message"]


def test_run_consultation_llm_rewrite_message(monkeypatch) -> None:
    create_response = client.post(
        "/api/v1/knowledge/qa-pairs",
        headers=auth_headers(),
        json={
            "question": "洗衣房在哪里",
            "similar_questions": ["哪里可以洗衣服"],
            "standard_answer": "洗衣房在 3 楼，24 小时开放。",
            "answer_mode": "rewrite_by_llm",
            "action_type": "broadcast",
            "manual_transfer_round": None,
            "transfer_target_name": None,
            "transfer_target_number": None,
            "work_order_type_id": None,
            "validity_type": "permanent",
            "valid_from": None,
            "valid_to": None,
            "tags": ["洗衣"],
        },
    )
    assert create_response.status_code == 201
    qa_id = create_response.json()["id"]

    publish_response = client.post(
        f"/api/v1/knowledge/qa-pairs/{qa_id}/publish",
        headers=auth_headers(),
    )
    assert publish_response.status_code == 200

    monkeypatch.setattr(
        conversation_service,
        "rewrite_consultation_answer",
        lambda user_message, standard_answer: ConsultationRewriteResult(
            answer="您好，洗衣房在 3 楼，24 小时开放，您可以随时前往使用。",
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_controlled_rewrite",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "洗衣房在哪里"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["assistant_message"] == "您好，洗衣房在 3 楼，24 小时开放，您可以随时前往使用。"
    assert payload["debug"]["reply_strategy"] == "qa_pair_gemini_controlled_rewrite"
    assert payload["debug"]["llm_provider"] == "gemini"
    assert payload["debug"]["llm_model"] == "gemini-2.5-flash"
    assert payload["debug"]["llm_error"] is None


def test_run_consultation_llm_fallback_to_standard_answer(monkeypatch) -> None:
    create_response = client.post(
        "/api/v1/knowledge/qa-pairs",
        headers=auth_headers(),
        json={
            "question": "健身房几点开门",
            "similar_questions": [],
            "standard_answer": "健身房每天早上 6 点开放，晚上 11 点关闭。",
            "answer_mode": "rewrite_by_llm",
            "action_type": "broadcast",
            "manual_transfer_round": None,
            "transfer_target_name": None,
            "transfer_target_number": None,
            "work_order_type_id": None,
            "validity_type": "permanent",
            "valid_from": None,
            "valid_to": None,
            "tags": ["健身房"],
        },
    )
    assert create_response.status_code == 201
    qa_id = create_response.json()["id"]

    publish_response = client.post(
        f"/api/v1/knowledge/qa-pairs/{qa_id}/publish",
        headers=auth_headers(),
    )
    assert publish_response.status_code == 200

    monkeypatch.setattr(
        conversation_service,
        "rewrite_consultation_answer",
        lambda user_message, standard_answer: ConsultationRewriteResult(
            answer=standard_answer,
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_error_fallback",
            error="mock_timeout",
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "健身房几点开门"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["assistant_message"] == "健身房每天早上 6 点开放，晚上 11 点关闭。"
    assert payload["debug"]["reply_strategy"] == "qa_pair_gemini_error_fallback"
    assert payload["debug"]["llm_provider"] == "gemini"
    assert payload["debug"]["llm_model"] == "gemini-2.5-flash"
    assert payload["debug"]["llm_error"] == "mock_timeout"


def test_manual_transfer_round_executes_on_nth_same_qa_hit() -> None:
    create_response = client.post(
        "/api/v1/knowledge/qa-pairs",
        headers=auth_headers(),
        json={
            "question": "停车场收费规则",
            "similar_questions": ["停车怎么收费"],
            "standard_answer": "住店客人免费停车，非住店客人按小时收费。",
            "answer_mode": "fixed_script",
            "action_type": "broadcast",
            "manual_transfer_round": 2,
            "transfer_target_name": "前台",
            "transfer_target_number": "8001",
            "work_order_type_id": None,
            "validity_type": "permanent",
            "valid_from": None,
            "valid_to": None,
            "tags": ["停车"],
        },
    )
    assert create_response.status_code == 201
    qa_id = create_response.json()["id"]

    publish_response = client.post(
        f"/api/v1/knowledge/qa-pairs/{qa_id}/publish",
        headers=auth_headers(),
    )
    assert publish_response.status_code == 200

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "停车怎么收费"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    assert "转接前台" not in first_payload["assistant_message"]
    assert first_payload["debug"]["source"] == "qa_pair"

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "停车场收费规则"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["source"] == "qa_pair"
    assert second_payload["debug"]["reply_strategy"] == "qa_pair_fixed_script_manual_transfer_round_execute"
    assert "转接前台" in second_payload["assistant_message"]
    assert "8001" in second_payload["assistant_message"]


def test_run_document_draft_fallback_message() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "parking-faq.txt",
                "停车场怎么收费：住店客人可免费停车。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    extract_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/extract",
        headers=auth_headers(),
    )
    assert extract_response.status_code == 200

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "停车场怎么收费"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "consultation"
    assert payload["debug"]["matched_intent_type"] == "consultation"
    assert payload["debug"]["source"] == "document_draft"
    assert payload["debug"]["knowledge_evidences"]
    assert payload["debug"]["knowledge_evidences"][0]["source"] == "document_draft"
    assert "免费停车" in payload["assistant_message"]


def test_run_consultation_rag_when_no_qa_or_draft_hit(monkeypatch) -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "pool-faq.txt",
                "泳池开放时间：每天 8 点到 22 点。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer="您好，泳池每天 8 点到 22 点开放。",
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_grounded_generation",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "泳池几点开放"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "consultation"
    assert payload["debug"]["matched_intent_type"] == "consultation"
    assert payload["debug"]["source"] == "rag"
    assert payload["debug"]["knowledge_evidences"]
    assert payload["debug"]["knowledge_evidences"][0]["source"] == "rag"
    assert payload["debug"]["reply_strategy"] == "rag_gemini_grounded_generation"
    assert payload["debug"]["llm_provider"] == "gemini"
    assert payload["assistant_message"] == "您好，泳池每天 8 点到 22 点开放。"


def test_run_consultation_rag_follow_up_uses_previous_turn_context(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "parking-context.txt",
                (
                    "停车场收费说明。\n"
                    "住店客人可免费停车。\n"
                    "不住店客人一小时内停车免费，超过一小时每小时收费6元。"
                ),
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer=fallback_answer,
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_error_fallback",
            error="mock_for_context_assert",
        ),
    )

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "停车场有吗"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    follow_up_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "那住店的客人呢"},
    )
    assert follow_up_response.status_code == 200
    payload = follow_up_response.json()

    assert payload["debug"]["source"] == "rag"
    assert "住店客人可免费停车" in payload["assistant_message"]
    assert "不住店客人" not in payload["assistant_message"]


def test_rag_follow_up_rewrites_query_to_focus_subject(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    captured_queries: list[str] = []

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        captured_queries.append(query)
        chunk = SimpleNamespace(
            id="chunk-1",
            document_name="parking-faq.txt",
            content="住店客人可免费停车。不住店客人一小时内免费，超过一小时每小时收费6元。",
            chunk_index=0,
        )
        return [(chunk, 0.72)]

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer=fallback_answer,
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_error_fallback",
            error="mock_for_query_focus",
        ),
    )

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "停车场有吗"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    follow_up_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "那住店客人呢"},
    )
    assert follow_up_response.status_code == 200
    payload = follow_up_response.json()

    assert payload["debug"]["source"] == "rag"
    assert captured_queries
    assert captured_queries[-1] == "住店客人停车怎么收费"
    assert "住店客人可免费停车" in payload["assistant_message"]
    assert "不住店客人" not in payload["assistant_message"]


def test_short_attribute_follow_up_reuses_previous_topic_for_retrieval(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    captured_queries: list[str] = []

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        captured_queries.append(query)
        chunk = SimpleNamespace(
            id="chunk-breakfast",
            document_name="breakfast-faq.txt",
            content="早餐厅服务时间为7:00-10:00。",
            chunk_index=0,
        )
        return [(chunk, 0.76)]

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer=fallback_answer,
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_error_fallback",
            error="mock_for_short_follow_up",
        ),
    )

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "早餐在哪里"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    follow_up_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "几点啊"},
    )
    assert follow_up_response.status_code == 200
    payload = follow_up_response.json()

    assert payload["debug"]["source"] == "rag"
    assert captured_queries
    assert captured_queries[-1] == "早餐在哪里；补充追问：几点啊"
    assert "7:00-10:00" in payload["assistant_message"]


def test_short_attribute_follow_up_retries_with_additional_rag_queries(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))
    monkeypatch.setattr(
        conversation_service,
        "analyze_contextual_user_intent",
        lambda **kwargs: SimpleNamespace(
            intent_type="consultation",
            consultation_query=None,
            confidence=0.0,
            provider=None,
            model=None,
            strategy="rule_based_contextual_intent",
            error=None,
        ),
    )

    captured_queries: list[str] = []

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        captured_queries.append(query)

        if query in {"早餐在哪", "早餐在哪里"}:
            chunk = SimpleNamespace(
                id="chunk-breakfast-location",
                document_name="breakfast-faq.txt",
                content="早餐厅在2楼。",
                chunk_index=0,
            )
            return [(chunk, 0.72)]

        if query == "早餐在哪 几点":
            chunk = SimpleNamespace(
                id="chunk-breakfast-time",
                document_name="breakfast-faq.txt",
                content="早餐厅服务时间为7:00-10:00。",
                chunk_index=1,
            )
            return [(chunk, 0.78)]

        return []

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer=fallback_answer,
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_error_fallback",
            error="mock_for_retrieval_retry",
        ),
    )

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "早餐在哪"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]
    first_turn_query_count = len(captured_queries)

    follow_up_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "几点"},
    )
    assert follow_up_response.status_code == 200
    payload = follow_up_response.json()

    second_turn_queries = captured_queries[first_turn_query_count:]
    assert second_turn_queries
    assert second_turn_queries[0] == "早餐在哪；补充追问：几点"
    assert "早餐在哪 几点" in second_turn_queries
    assert payload["debug"]["source"] == "rag"
    assert "7:00-10:00" in payload["assistant_message"]


def test_multi_turn_intent_analysis_query_override(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    captured_queries: list[str] = []

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        captured_queries.append(query)
        chunk = SimpleNamespace(
            id="chunk-breakfast-time",
            document_name="breakfast-faq.txt",
            content="早餐服务时间为7:00-10:00。",
            chunk_index=0,
        )
        return [(chunk, 0.78)]

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "analyze_contextual_user_intent",
        lambda **kwargs: SimpleNamespace(
            intent_type="consultation",
            consultation_query="早餐几点开始供应",
            confidence=0.92,
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_contextual_intent",
            error=None,
        ),
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer=fallback_answer,
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_error_fallback",
            error="mock_contextual_intent_override",
        ),
    )

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "早餐在哪里"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "我明白了"},
    )
    assert second_response.status_code == 200

    third_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "那几点啊"},
    )
    assert third_response.status_code == 200
    payload = third_response.json()

    assert payload["debug"]["source"] == "rag"
    assert captured_queries
    assert captured_queries[-1] == "早餐几点开始供应"
    assert "7:00-10:00" in payload["assistant_message"]


def test_semantic_memory_summary_is_persisted_across_turns() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "早餐在哪里"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]
    first_session = first_response.json()["session"]

    assert first_session["semantic_memory_summary"] is not None
    assert "用户诉求:早餐在哪里" in first_session["semantic_memory_summary"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "好的，谢谢"},
    )
    assert second_response.status_code == 200
    second_session = second_response.json()["session"]

    assert second_session["semantic_memory_summary"] is not None
    assert "用户诉求:早餐在哪里" in second_session["semantic_memory_summary"]


def test_rag_low_confidence_with_llm_error_returns_cautious_answer(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        chunk = SimpleNamespace(
            id="chunk-low-confidence",
            document_name="parking-faq-low-score.txt",
            content="不住店客人一小时内免费，超过一小时每小时收费6元。",
            chunk_index=0,
        )
        return [(chunk, 0.33)]

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer="亲爱的，不住店客人一小时内停车免费，超过一小时每小时收费6元。",
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_error_fallback",
            error="gemini_http_429:mock_quota_exceeded",
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "停车场怎么收费"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["source"] == "rag"
    assert payload["debug"]["reply_strategy"] == "rag_low_confidence_guard_gemini_error_fallback"
    assert payload["debug"]["llm_error"] == "gemini_http_429:mock_quota_exceeded"
    assert "转人工" in payload["assistant_message"]


def test_rag_focus_guard_returns_not_found_when_retrieved_topic_mismatches_query(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    llm_called = {"value": False}

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        chunk = SimpleNamespace(
            id="chunk-parking-topic",
            document_name="parking-faq.txt",
            content="酒店为住店客人提供免费停车服务，不住店客人超过一小时按每小时收费6元。",
            chunk_index=0,
        )
        return [(chunk, 0.95)]

    def fake_generate_consultation_answer_from_context(*args, **kwargs):
        llm_called["value"] = True
        return ConsultationRAGResult(
            answer="您好，酒店设有游泳池。",
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_grounded_generation",
            error=None,
        )

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        fake_generate_consultation_answer_from_context,
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "酒店有游泳池吗"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["source"] == "rag"
    assert payload["debug"]["reply_strategy"] == "rag_focus_guard_no_relevant_evidence"
    assert payload["debug"]["fallback_reason"] == "rag_focus_not_covered"
    assert "转人工" in payload["assistant_message"]
    assert llm_called["value"] is False


def test_rag_existence_consistency_guard_blocks_unsupported_existence_claim(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        chunk = SimpleNamespace(
            id="chunk-pool-topic",
            document_name="pool-faq.txt",
            content="室内泳池不单独开放，要有沙滩门票才能使用，开放时间为6月到8月底13:00-18:30。",
            chunk_index=0,
        )
        return [(chunk, 0.83)]

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer="您好，酒店不提供泳池服务。",
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_grounded_generation",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "酒店有游泳池吗"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["source"] == "rag"
    assert payload["debug"]["reply_strategy"] == "rag_existence_consistency_guard_gemini_grounded_generation"
    assert "不提供泳池" not in payload["assistant_message"]
    assert "转人工" in payload["assistant_message"]


def test_pending_action_executes_transfer_on_explicit_completion_follow_up(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    retrieval_queries: list[str] = []

    def fake_retrieve_document_chunks_for_query(hotel_code: str, query: str, limit: int):
        retrieval_queries.append(query)
        chunk = SimpleNamespace(
            id="chunk-laundry",
            document_name="laundry-faq.txt",
            content="酒店在4层提供免费自助洗衣房。如已填写完，请对我说，转客房部。",
            chunk_index=0,
        )
        return [(chunk, 0.74)]

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        fake_retrieve_document_chunks_for_query,
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer="亲爱的，酒店在4层提供免费自助洗衣房，也提供收费洗衣服务。如已填写完洗衣单，请对我说，转客房部。",
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_grounded_generation",
            error=None,
        ),
    )

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "有洗衣服务吗"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    first_query_count = len(retrieval_queries)

    assert first_payload["session"]["pending_action"] is not None
    assert first_payload["session"]["pending_action"]["action_type"] == "transfer"
    assert first_payload["session"]["pending_action"]["target_name"] == "客房部"

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "我填好了"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["reply_strategy"] == "pending_action_transfer_execute"
    assert "转接客房部" in second_payload["assistant_message"]
    assert second_payload["session"]["pending_action"] is None
    assert len(retrieval_queries) == first_query_count


def test_pending_action_uses_safety_guard_on_ambiguous_completion(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "list_drafts", lambda hotel_code: SimpleNamespace(items=[]))

    monkeypatch.setattr(
        conversation_service,
        "retrieve_document_chunks_for_query",
        lambda hotel_code, query, limit: [
            (
                SimpleNamespace(
                    id="chunk-laundry-confirm",
                    document_name="laundry-faq.txt",
                    content="如已填写完，请对我说，转客房部。",
                    chunk_index=0,
                ),
                0.72,
            )
        ],
    )
    monkeypatch.setattr(
        conversation_service,
        "generate_consultation_answer_from_context",
        lambda user_message, contexts, fallback_answer, **kwargs: ConsultationRAGResult(
            answer="亲爱的，如已填写完洗衣单，请对我说，转客房部。",
            provider="gemini",
            model="gemini-2.5-flash",
            strategy="gemini_grounded_generation",
            error=None,
        ),
    )

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "酒店有洗衣服务吗"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "好了"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["reply_strategy"] == "pending_action_confirm_guard"
    assert "确认一下" in second_payload["assistant_message"]
    assert second_payload["session"]["pending_action"] is not None
    assert second_payload["session"]["pending_action"]["awaiting_confirmation"] is True

    third_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "是的"},
    )
    assert third_response.status_code == 200
    third_payload = third_response.json()

    assert third_payload["debug"]["reply_strategy"] == "pending_action_transfer_execute"
    assert "转接客房部" in third_payload["assistant_message"]
    assert third_payload["session"]["pending_action"] is None


def test_run_fallback_message_when_no_knowledge_hits() -> None:
    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "帮我预订一架私人飞机"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "fallback"
    assert payload["debug"]["matched_intent_type"] == "fallback"
    assert payload["debug"]["source"] == "fallback"
    assert payload["debug"]["fallback_reason"] == "no_consultation_or_service_hit"


def test_manual_handoff_request_routes_to_transfer_category() -> None:
    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "请帮我转人工"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "transfer"
    assert payload["debug"]["matched_intent_type"] == "transfer"
    assert payload["debug"]["source"] == "transfer_rule"
    assert payload["debug"]["reply_strategy"] == "rule_transfer_manual_handoff"
    assert payload["session"]["current_intent_type"] == "transfer"
    assert payload["session"]["last_source"] == "transfer_rule"
    assert "转接人工同事" in payload["assistant_message"]


def test_explicit_transfer_target_routes_to_transfer_category() -> None:
    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "帮我转礼宾"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "transfer"
    assert payload["debug"]["matched_intent_type"] == "transfer"
    assert payload["debug"]["source"] == "transfer_rule"
    assert payload["debug"]["reply_strategy"] == "rule_transfer_explicit_target"
    assert payload["session"]["current_intent_type"] == "transfer"
    assert payload["session"]["last_source"] == "transfer_rule"
    assert "转接礼宾" in payload["assistant_message"]


def test_route_arbitration_can_force_transfer_category(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "_should_run_route_arbitration", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        conversation_service,
        "arbitrate_primary_route_with_llm",
        lambda **_kwargs: SimpleNamespace(
            intent_type="transfer",
            service_intent_code=None,
            confidence=0.93,
            reason="用户表达需要人工承接",
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_primary_route_arbitration",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "这个问题我需要有人接一下"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent"] == "transfer"
    assert payload["debug"]["matched_intent_type"] == "transfer"
    assert payload["debug"]["source"] == "transfer_rule"
    assert payload["debug"]["reply_strategy"] == "deepseek_primary_route_arbitration_transfer"
    assert payload["debug"]["llm_provider"] == "deepseek"
    assert payload["debug"]["llm_model"] == "deepseek-chat"
    assert payload["session"]["current_intent_type"] == "transfer"


def test_route_arbitration_can_force_service_category(monkeypatch) -> None:
    monkeypatch.setattr(conversation_service, "_should_run_route_arbitration", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        conversation_service,
        "arbitrate_primary_route_with_llm",
        lambda **_kwargs: SimpleNamespace(
            intent_type="service",
            service_intent_code="repair",
            confidence=0.89,
            reason="用户在描述维修诉求",
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_primary_route_arbitration",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "房间的灯有点问题"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["current_service_intent_name"] == "维修"
    assert "deepseek_primary_route_arbitration" in payload["debug"]["reply_strategy"]
    assert payload["debug"]["llm_provider"] in {None, "deepseek"}
    assert payload["session"]["current_intent_type"] == "service"


def test_run_deliver_items_service_flow_with_post_completion_clarify() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    assert first_payload["debug"]["matched_intent_type"] == "service"
    assert first_payload["debug"]["current_service_intent_name"] == "送物"
    assert first_payload["debug"]["service_state"] == "confirming"
    assert first_payload["debug"]["source"] == "service_fsm"
    assert len(first_payload["debug"]["collected_slots"]["items"]) == 1

    confirm_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "好的，确认"},
    )
    assert confirm_response.status_code == 200
    confirm_payload = confirm_response.json()

    assert confirm_payload["session"]["status"] == "completed"
    assert confirm_payload["debug"]["service_state"] == "completed"
    assert confirm_payload["debug"]["simulated_action"]["action_type"] == "simulate_deliver_items"
    assert "还有其他需要帮助" in confirm_payload["assistant_message"]

    ambiguous_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "不要了"},
    )
    assert ambiguous_response.status_code == 200
    ambiguous_payload = ambiguous_response.json()

    assert ambiguous_payload["debug"]["service_state"] == "clarifying"
    assert ambiguous_payload["debug"]["clarification_reason"] == "post_completion_ambiguous_stop"

    final_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "我是说不需要更多帮助了"},
    )
    assert final_response.status_code == 200
    final_payload = final_response.json()

    assert final_payload["session"]["status"] == "completed"
    assert final_payload["debug"]["service_state"] == "completed"
    assert final_payload["debug"]["current_service_intent_name"] == "送物"


def test_completion_message_appends_summary_when_template_has_no_summary_placeholder() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(
        item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items"
    )

    update_intent_response = client.put(
        f"/api/v1/service-config/intents/{deliver_intent['id']}",
        headers=auth_headers(),
        json={
            **deliver_intent,
            "completion_template": "好的，已为您安排送物服务，请稍候。",
        },
    )
    assert update_intent_response.status_code == 200

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    confirm_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "确认"},
    )
    assert confirm_response.status_code == 200
    confirm_payload = confirm_response.json()

    assert confirm_payload["session"]["status"] == "completed"
    assert confirm_payload["debug"]["service_state"] == "completed"
    assert "本次已记录：" in confirm_payload["assistant_message"]
    assert "x2" in confirm_payload["assistant_message"]
    assert "还有其他需要帮助" in confirm_payload["assistant_message"]


def test_more_help_turn_allows_new_service_intent_routing() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    confirm_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "确认"},
    )
    assert confirm_response.status_code == 200
    confirm_payload = confirm_response.json()
    assert confirm_payload["debug"]["service_state"] == "completed"
    assert "还有其他需要帮助" in confirm_payload["assistant_message"]

    new_request_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "空调不制冷，快来修一下"},
    )
    assert new_request_response.status_code == 200
    new_request_payload = new_request_response.json()

    assert new_request_payload["debug"]["matched_intent_type"] == "service"
    assert new_request_payload["debug"]["current_service_intent_name"] == "维修"
    assert new_request_payload["debug"]["reply_strategy"] == "service_fsm_repair"
    assert new_request_payload["debug"]["service_state"] == "slot_filling"
    assert "是否允许工程师" in new_request_payload["assistant_message"]


def test_render_service_summary_uses_schema_labels_for_generic_intent() -> None:
    summary = conversation_service._render_service_summary(  # noqa: SLF001
        "deliver_room_card",
        {
            "card_count": 1,
            "dropoff_location": "放房间",
        },
        [
            {
                "slot_key": "card_count",
                "slot_name": "房卡数量",
                "confirm_label": "房卡数量",
                "display_order": 1,
            },
            {
                "slot_key": "dropoff_location",
                "slot_name": "送达位置",
                "confirm_label": "送达位置",
                "display_order": 2,
            },
        ],
    )

    assert "房卡数量：1" in summary
    assert "送达位置：放房间" in summary


def test_run_repair_service_flow() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "空调不制冷，快来修一下"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    assert first_payload["debug"]["matched_intent_type"] == "service"
    assert first_payload["debug"]["current_service_intent_name"] == "维修"
    assert first_payload["debug"]["service_state"] == "slot_filling"
    assert "是否允许工程师" in first_payload["assistant_message"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "可以，他自己进房就行"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["service_state"] == "confirming"
    assert second_payload["debug"]["collected_slots"]["allow_entry"] == "是"
    assert "请确认" in second_payload["assistant_message"]


def test_service_missing_slot_uses_template_follow_up_when_config_prompt_blank() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(
        item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items"
    )

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    placement_slot = next(
        item for item in slots_response.json()["items"] if item["slot_key"] == "placement_location"
    )

    update_slot_response = client.put(
        f"/api/v1/service-config/slots/{placement_slot['id']}",
        headers=auth_headers(),
        json={
            **placement_slot,
            "follow_up_prompt": " ",
        },
    )
    assert update_slot_response.status_code == 200

    create_binding_response = client.post(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        json={
            "service_intent_id": deliver_intent["id"],
            "slot_id": placement_slot["id"],
            "display_order": 4,
            "is_required": True,
            "override_default_value": None,
            "override_follow_up_prompt": None,
            "override_clarify_prompt": None,
            "override_validation_rules": [],
            "is_enabled": True,
        },
    )
    assert create_binding_response.status_code == 201

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["service_state"] == "slot_filling"
    assert payload["debug"]["slot_prompt_slot_key"] == "placement_location"
    assert payload["debug"]["slot_prompt_type"] == "follow_up"
    assert payload["debug"]["slot_prompt_source"] == "template_follow_up:deliver_items.placement_location"
    assert any(token in payload["assistant_message"] for token in ("放在房间哪里", "放置位置"))


def test_service_missing_slot_prefers_binding_override_follow_up_prompt() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(
        item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items"
    )

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    placement_slot = next(
        item for item in slots_response.json()["items"] if item["slot_key"] == "placement_location"
    )

    override_prompt = "好的，麻烦告诉我放置位置，我来安排送达。"
    create_binding_response = client.post(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        json={
            "service_intent_id": deliver_intent["id"],
            "slot_id": placement_slot["id"],
            "display_order": 4,
            "is_required": True,
            "override_default_value": None,
            "override_follow_up_prompt": override_prompt,
            "override_clarify_prompt": None,
            "override_validation_rules": [],
            "is_enabled": True,
        },
    )
    assert create_binding_response.status_code == 201

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["service_state"] == "slot_filling"
    assert payload["debug"]["slot_prompt_slot_key"] == "placement_location"
    assert payload["debug"]["slot_prompt_type"] == "follow_up"
    assert payload["debug"]["slot_prompt_source"] == "binding_override_follow_up"
    assert payload["assistant_message"] == override_prompt


def test_service_missing_slot_second_turn_uses_template_clarify_prompt() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(
        item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items"
    )

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    placement_slot = next(
        item for item in slots_response.json()["items"] if item["slot_key"] == "placement_location"
    )
    update_slot_response = client.put(
        f"/api/v1/service-config/slots/{placement_slot['id']}",
        headers=auth_headers(),
        json={
            **placement_slot,
            "follow_up_prompt": " ",
            "clarify_prompt": " ",
        },
    )
    assert update_slot_response.status_code == 200

    create_binding_response = client.post(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        json={
            "service_intent_id": deliver_intent["id"],
            "slot_id": placement_slot["id"],
            "display_order": 4,
            "is_required": True,
            "override_default_value": None,
            "override_follow_up_prompt": None,
            "override_clarify_prompt": None,
            "override_validation_rules": [],
            "is_enabled": True,
        },
    )
    assert create_binding_response.status_code == 201

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    assert first_payload["debug"]["slot_prompt_type"] == "follow_up"
    assert first_payload["debug"]["slot_prompt_source"] == "template_follow_up:deliver_items.placement_location"

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "先这样"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["service_state"] == "slot_filling"
    assert second_payload["debug"]["slot_prompt_slot_key"] == "placement_location"
    assert second_payload["debug"]["slot_prompt_type"] == "clarify"
    assert second_payload["debug"]["slot_prompt_source"] == "template_clarify:deliver_items.placement_location"
    assert second_payload["debug"]["clarification_reason"] == "slot_value_not_understood"


def test_service_missing_slot_second_turn_prefers_binding_override_clarify_prompt() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(
        item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items"
    )

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    placement_slot = next(
        item for item in slots_response.json()["items"] if item["slot_key"] == "placement_location"
    )

    override_follow_up_prompt = "请告诉我放置位置。"
    override_clarify_prompt = "抱歉我还没听清放置位置，麻烦再说具体一点。"
    create_binding_response = client.post(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        json={
            "service_intent_id": deliver_intent["id"],
            "slot_id": placement_slot["id"],
            "display_order": 4,
            "is_required": True,
            "override_default_value": None,
            "override_follow_up_prompt": override_follow_up_prompt,
            "override_clarify_prompt": override_clarify_prompt,
            "override_validation_rules": [],
            "is_enabled": True,
        },
    )
    assert create_binding_response.status_code == 201

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    assert first_payload["assistant_message"] == override_follow_up_prompt
    assert first_payload["debug"]["slot_prompt_source"] == "binding_override_follow_up"
    assert first_payload["debug"]["slot_prompt_type"] == "follow_up"

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "还没想好"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["assistant_message"] == override_clarify_prompt
    assert second_payload["debug"]["slot_prompt_source"] == "binding_override_clarify"
    assert second_payload["debug"]["slot_prompt_type"] == "clarify"
    assert second_payload["debug"]["clarification_reason"] == "slot_value_not_understood"


def test_run_service_multi_intent_queue_flow() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水，空调不制冷快来修一下"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    assert first_payload["debug"]["matched_intent_type"] == "service"
    assert first_payload["debug"]["current_service_intent_name"] == "送物"
    assert first_payload["debug"]["service_state"] == "confirming"
    assert len(first_payload["session"]["queued_intents"]) == 1
    assert first_payload["session"]["queued_intents"][0]["intent_name"] == "维修"

    confirm_delivery_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "确认"},
    )
    assert confirm_delivery_response.status_code == 200
    confirm_delivery_payload = confirm_delivery_response.json()

    assert confirm_delivery_payload["debug"]["simulated_action"]["action_type"] == "simulate_deliver_items"
    assert confirm_delivery_payload["session"]["current_service_intent_name"] == "维修"
    assert confirm_delivery_payload["session"]["dialogue_state"] == "slot_filling"
    assert "继续处理您刚才的维修需求" in confirm_delivery_payload["assistant_message"]
    assert "是否允许工程师" in confirm_delivery_payload["assistant_message"]

    fill_repair_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "可以，他自己进房就行"},
    )
    assert fill_repair_response.status_code == 200
    fill_repair_payload = fill_repair_response.json()

    assert fill_repair_payload["debug"]["current_service_intent_name"] == "维修"
    assert fill_repair_payload["debug"]["service_state"] == "confirming"
    assert fill_repair_payload["debug"]["collected_slots"]["allow_entry"] == "是"

    confirm_repair_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "确认"},
    )
    assert confirm_repair_response.status_code == 200
    confirm_repair_payload = confirm_repair_response.json()

    assert confirm_repair_payload["session"]["status"] == "completed"
    assert confirm_repair_payload["debug"]["simulated_action"]["action_type"] == "simulate_repair"
    assert "还需要我继续帮您处理其他事情吗" in confirm_repair_payload["assistant_message"]


def test_wakeup_appointment_extracts_wakeup_time_on_follow_up_turn() -> None:
    apply_preset_response = client.post(
        "/api/v1/service-config/industry-presets/hotel/apply",
        headers=auth_headers(),
        json={
            "intents": [
                {
                    "intent_code": "wakeup_appointment",
                    "enabled": True,
                    "slot_selections": [
                        {"slot_key": "wakeup_time", "enabled": True, "is_required": True},
                        {"slot_key": "target_room_number", "enabled": True, "is_required": False},
                    ],
                }
            ]
        },
    )
    assert apply_preset_response.status_code == 200

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "帮我预约叫醒服务"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    assert first_payload["debug"]["matched_intent_type"] == "service"
    assert first_payload["debug"]["reply_strategy"] == "service_fsm_wakeup_appointment"
    assert first_payload["debug"]["service_state"] == "slot_filling"
    assert "wakeup_time" in first_payload["debug"]["missing_slots"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "明天8点之后"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["matched_intent_type"] == "service"
    assert second_payload["debug"]["reply_strategy"] == "service_fsm_wakeup_appointment"
    assert second_payload["debug"]["service_state"] == "confirming"
    assert second_payload["debug"]["missing_slots"] == []
    assert second_payload["debug"]["collected_slots"]["wakeup_time"] == "明天8点之后"
    assert "叫醒时间：明天8点之后" in second_payload["assistant_message"]


def test_wakeup_appointment_uses_llm_slot_fallback_for_chinese_time_expression(monkeypatch) -> None:
    apply_preset_response = client.post(
        "/api/v1/service-config/industry-presets/hotel/apply",
        headers=auth_headers(),
        json={
            "intents": [
                {
                    "intent_code": "wakeup_appointment",
                    "enabled": True,
                    "slot_selections": [
                        {"slot_key": "wakeup_time", "enabled": True, "is_required": True},
                        {"slot_key": "target_room_number", "enabled": True, "is_required": False},
                    ],
                }
            ]
        },
    )
    assert apply_preset_response.status_code == 200

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "帮我预约叫醒服务"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    assert first_payload["debug"]["service_state"] == "slot_filling"
    assert "wakeup_time" in first_payload["debug"]["missing_slots"]

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={"wakeup_time": "明早八点"},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "明早八点"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["reply_strategy"] == "service_fsm_wakeup_appointment"
    assert second_payload["debug"]["service_state"] == "confirming"
    assert second_payload["debug"]["missing_slots"] == []
    assert second_payload["debug"]["collected_slots"]["wakeup_time"] == "明早八点"
    assert second_payload["debug"]["llm_provider"] == "deepseek"
    assert second_payload["debug"]["llm_model"] == "deepseek-chat"
    assert second_payload["debug"]["llm_error"] is None
    assert "叫醒时间：明早八点" in second_payload["assistant_message"]


def test_deliver_items_llm_slot_fallback_can_map_non_standard_item_phrase_to_catalog(monkeypatch) -> None:
    create_item_response = client.post(
        "/api/v1/service-config/items",
        headers=auth_headers(),
        json={
            "item_name": "浴缸套",
            "aliases": [],
            "guide_script": None,
            "option_values": [],
            "option_prompt": None,
            "default_quantity": 1,
            "max_quantity": 2,
            "over_limit_script": "抱歉，浴缸套单次最多可送 2 份。",
            "out_of_stock_script": "抱歉，当前浴缸套暂时缺货。",
            "is_enabled": True,
        },
    )
    assert create_item_response.status_code == 201

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "我要送物"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    assert first_payload["debug"]["matched_intent_type"] == "service"
    assert "item_name" in first_payload["debug"]["missing_slots"]

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={"item_name": "洗澡那个一次性的薄膜"},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "洗澡那个一次性的薄膜"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["matched_intent_type"] == "service"
    assert second_payload["debug"]["llm_provider"] == "deepseek"
    assert second_payload["debug"]["llm_model"] == "deepseek-chat"
    assert second_payload["debug"]["llm_error"] is None
    collected_items = second_payload["debug"]["collected_slots"]["items"]
    assert collected_items
    assert collected_items[0]["item_name"] == "浴缸套"
    assert "quantity" in second_payload["debug"]["missing_slots"]


def test_deliver_items_llm_slot_fallback_keeps_quantity_when_model_returns_quantity_first(monkeypatch) -> None:
    create_item_response = client.post(
        "/api/v1/service-config/items",
        headers=auth_headers(),
        json={
            "item_name": "浴缸套",
            "aliases": [],
            "guide_script": None,
            "option_values": [],
            "option_prompt": None,
            "default_quantity": 1,
            "max_quantity": 3,
            "over_limit_script": "抱歉，浴缸套单次最多可送 3 份。",
            "out_of_stock_script": "抱歉，当前浴缸套暂时缺货。",
            "is_enabled": True,
        },
    )
    assert create_item_response.status_code == 201

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "送物"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={"quantity": 2, "item_name": "洗澡那个一次性的薄膜"},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "洗澡那个一次性的薄膜"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    collected_items = second_payload["debug"]["collected_slots"]["items"]
    assert collected_items
    assert collected_items[0]["item_name"] == "浴缸套"
    assert collected_items[0]["quantity"] == 2
    assert collected_items[0]["quantity_explicit"] is True


def test_deliver_items_first_turn_uses_llm_slot_fallback_for_missing_item_name(monkeypatch) -> None:
    create_item_response = client.post(
        "/api/v1/service-config/items",
        headers=auth_headers(),
        json={
            "item_name": "浴缸套",
            "aliases": [],
            "guide_script": None,
            "option_values": [],
            "option_prompt": None,
            "default_quantity": 1,
            "max_quantity": 3,
            "over_limit_script": "抱歉，浴缸套单次最多可送 3 份。",
            "out_of_stock_script": "抱歉，当前浴缸套暂时缺货。",
            "is_enabled": True,
        },
    )
    assert create_item_response.status_code == 201

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={"item_name": "浴缸套"},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "我要送物，泡澡那个一次性东西"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["llm_provider"] == "deepseek"
    assert payload["debug"]["llm_model"] == "deepseek-chat"
    assert payload["debug"]["llm_error"] is None
    collected_items = payload["debug"]["collected_slots"]["items"]
    assert collected_items
    assert collected_items[0]["item_name"] == "浴缸套"
    assert payload["debug"]["slot_prompt_slot_key"] == "quantity"
    assert "item_name" not in payload["debug"]["missing_slots"]
    assert "quantity" in payload["debug"]["missing_slots"]


def test_deliver_items_first_turn_uses_llm_multi_candidates_prompt_for_generic_item(monkeypatch) -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    generic_pen_item = next((item for item in items_response.json()["items"] if item["item_name"] == "笔"), None)
    if generic_pen_item is not None and generic_pen_item.get("is_enabled"):
        disable_generic_pen_response = client.put(
            f"/api/v1/service-config/items/{generic_pen_item['id']}",
            headers=auth_headers(),
            json={
                **generic_pen_item,
                "is_enabled": False,
            },
        )
        assert disable_generic_pen_response.status_code == 200

    for target_name in ("圆珠笔", "铅笔"):
        item = next((item for item in items_response.json()["items"] if item["item_name"] == target_name), None)
        if item is None:
            create_response = client.post(
                "/api/v1/service-config/items",
                headers=auth_headers(),
                json={
                    "item_name": target_name,
                    "aliases": [],
                    "guide_script": None,
                    "option_values": [],
                    "option_prompt": None,
                    "default_quantity": 1,
                    "max_quantity": 5,
                    "over_limit_script": f"抱歉，{target_name}单次最多可送 5 个。",
                    "out_of_stock_script": f"抱歉，当前{target_name}暂时缺货。",
                    "is_enabled": True,
                },
            )
            assert create_response.status_code == 201
        else:
            update_response = client.put(
                f"/api/v1/service-config/items/{item['id']}",
                headers=auth_headers(),
                json={
                    **item,
                    "aliases": [],
                    "guide_script": None,
                    "option_values": [],
                    "option_prompt": None,
                },
            )
            assert update_response.status_code == 200

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={"item_name": ["圆珠笔", "铅笔"]},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "我要送物，黑色的笔"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["assistant_message"] == "我们有圆珠笔、铅笔，请问您要哪一种？"
    assert payload["debug"]["slot_prompt_source"] == "item_candidate_prompt"
    assert payload["debug"]["slot_prompt_slot_key"] == "item_name"
    assert payload["debug"]["llm_provider"] == "deepseek"
    assert payload["debug"]["llm_model"] == "deepseek-chat"


def test_deliver_items_first_turn_uses_user_message_candidates_when_llm_empty(monkeypatch) -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    generic_pen_item = next((item for item in items_response.json()["items"] if item["item_name"] == "笔"), None)
    if generic_pen_item is not None and generic_pen_item.get("is_enabled"):
        disable_generic_pen_response = client.put(
            f"/api/v1/service-config/items/{generic_pen_item['id']}",
            headers=auth_headers(),
            json={
                **generic_pen_item,
                "is_enabled": False,
            },
        )
        assert disable_generic_pen_response.status_code == 200

    for target_name in ("圆珠笔", "铅笔"):
        item = next((item for item in items_response.json()["items"] if item["item_name"] == target_name), None)
        if item is None:
            create_response = client.post(
                "/api/v1/service-config/items",
                headers=auth_headers(),
                json={
                    "item_name": target_name,
                    "aliases": [],
                    "guide_script": None,
                    "option_values": [],
                    "option_prompt": None,
                    "default_quantity": 1,
                    "max_quantity": 5,
                    "over_limit_script": f"抱歉，{target_name}单次最多可送 5 个。",
                    "out_of_stock_script": f"抱歉，当前{target_name}暂时缺货。",
                    "is_enabled": True,
                },
            )
            assert create_response.status_code == 201
        else:
            update_response = client.put(
                f"/api/v1/service-config/items/{item['id']}",
                headers=auth_headers(),
                json={
                    **item,
                    "aliases": [],
                    "guide_script": None,
                    "option_values": [],
                    "option_prompt": None,
                },
            )
            assert update_response.status_code == 200

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )
    monkeypatch.setattr(
        conversation_service,
        "detect_service_intent_and_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            intent_code="deliver_items",
            confidence=0.93,
            extracted_slots={},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_intent_routing",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "我要送物，黑色的笔"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["slot_prompt_source"] == "item_candidate_prompt"
    assert payload["debug"]["slot_prompt_slot_key"] == "item_name"
    assert payload["debug"]["llm_provider"] == "deepseek"
    assert payload["debug"]["llm_model"] == "deepseek-chat"
    assert payload["assistant_message"].startswith("我们有")
    assert "圆珠笔" in payload["assistant_message"]
    assert "铅笔" in payload["assistant_message"]
    assert payload["assistant_message"].endswith("请问您要哪一种？")


def test_deliver_items_does_not_map_shuibi_to_water(monkeypatch) -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200

    water_item = next((item for item in items_response.json()["items"] if item["item_name"] == "纯净水"), None)
    if water_item is None:
        water_item = next((item for item in items_response.json()["items"] if item["item_name"] == "矿泉水"), None)
    assert water_item is not None

    update_water_response = client.put(
        f"/api/v1/service-config/items/{water_item['id']}",
        headers=auth_headers(),
        json={
            **water_item,
            "item_name": "纯净水",
            "aliases": [],
            "guide_script": "矿泉水在抽屉里面，请您查看一下哟",
            "option_values": [],
            "option_prompt": None,
        },
    )
    assert update_water_response.status_code == 200

    generic_pen_item = next((item for item in items_response.json()["items"] if item["item_name"] == "笔"), None)
    if generic_pen_item is not None and generic_pen_item.get("is_enabled"):
        disable_generic_pen_response = client.put(
            f"/api/v1/service-config/items/{generic_pen_item['id']}",
            headers=auth_headers(),
            json={
                **generic_pen_item,
                "is_enabled": False,
            },
        )
        assert disable_generic_pen_response.status_code == 200

    for target_name in ("圆珠笔", "铅笔"):
        item = next((item for item in items_response.json()["items"] if item["item_name"] == target_name), None)
        if item is None:
            create_response = client.post(
                "/api/v1/service-config/items",
                headers=auth_headers(),
                json={
                    "item_name": target_name,
                    "aliases": [],
                    "guide_script": None,
                    "option_values": [],
                    "option_prompt": None,
                    "default_quantity": 1,
                    "max_quantity": 5,
                    "over_limit_script": f"抱歉，{target_name}单次最多可送 5 个。",
                    "out_of_stock_script": f"抱歉，当前{target_name}暂时缺货。",
                    "is_enabled": True,
                },
            )
            assert create_response.status_code == 201
        else:
            update_response = client.put(
                f"/api/v1/service-config/items/{item['id']}",
                headers=auth_headers(),
                json={
                    **item,
                    "aliases": [],
                    "guide_script": None,
                    "option_values": [],
                    "option_prompt": None,
                },
            )
            assert update_response.status_code == 200

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )
    monkeypatch.setattr(
        conversation_service,
        "detect_service_intent_and_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            intent_code="deliver_items",
            confidence=0.93,
            extracted_slots={},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_intent_routing",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送一根蓝色水笔"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["slot_prompt_source"] == "item_candidate_prompt"
    assert payload["debug"]["slot_prompt_slot_key"] == "item_name"
    assert payload["debug"]["llm_provider"] == "deepseek"
    assert payload["debug"]["llm_model"] == "deepseek-chat"
    assert payload["assistant_message"].startswith("我们有")
    assert "圆珠笔" in payload["assistant_message"]
    assert "铅笔" in payload["assistant_message"]
    assert "矿泉水在抽屉里面" not in payload["assistant_message"]


def test_deliver_items_maps_floor_towel_phrase_to_dijin_and_extracts_quantity(monkeypatch) -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200

    dijin_item = next((item for item in items_response.json()["items"] if item["item_name"] == "地巾"), None)
    if dijin_item is None:
        create_response = client.post(
            "/api/v1/service-config/items",
            headers=auth_headers(),
            json={
                "item_name": "地巾",
                "aliases": [],
                "guide_script": None,
                "option_values": [],
                "option_prompt": None,
                "default_quantity": 1,
                "max_quantity": 6,
                "over_limit_script": "抱歉，地巾单次最多可送 6 份。",
                "out_of_stock_script": "抱歉，当前地巾暂时缺货。",
                "is_enabled": True,
            },
        )
        assert create_response.status_code == 201
    else:
        update_response = client.put(
            f"/api/v1/service-config/items/{dijin_item['id']}",
            headers=auth_headers(),
            json={
                **dijin_item,
                "aliases": [],
                "guide_script": None,
                "option_values": [],
                "option_prompt": None,
                "is_enabled": True,
            },
        )
        assert update_response.status_code == 200

    monkeypatch.setattr(
        conversation_service,
        "extract_service_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            extracted_slots={},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_slot_extraction",
            error=None,
        ),
    )
    monkeypatch.setattr(
        conversation_service,
        "detect_service_intent_and_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            intent_code="deliver_items",
            confidence=0.93,
            extracted_slots={},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_intent_routing",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送一个地上垫那个毛巾"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    items = payload["debug"]["collected_slots"]["items"]
    assert items
    assert any(item["item_name"] == "地巾" for item in items)
    assert all(item["item_name"] != "毛巾" for item in items)
    dijin_slot = next(item for item in items if item["item_name"] == "地巾")
    assert dijin_slot["quantity"] == 1
    assert dijin_slot["quantity_explicit"] is True
    assert "quantity" not in payload["debug"]["missing_slots"]


def test_first_turn_wakeup_request_routes_by_llm_intent_with_slot_prefill(monkeypatch) -> None:
    apply_preset_response = client.post(
        "/api/v1/service-config/industry-presets/hotel/apply",
        headers=auth_headers(),
        json={
            "intents": [
                {
                    "intent_code": "wakeup_appointment",
                    "enabled": True,
                    "slot_selections": [
                        {"slot_key": "wakeup_time", "enabled": True, "is_required": True},
                        {"slot_key": "target_room_number", "enabled": True, "is_required": False},
                    ],
                }
            ]
        },
    )
    assert apply_preset_response.status_code == 200

    monkeypatch.setattr(
        conversation_service,
        "detect_service_intent_and_slots_with_llm",
        lambda **kwargs: SimpleNamespace(
            intent_code="wakeup_appointment",
            confidence=0.93,
            extracted_slots={"wakeup_time": "明天8点"},
            provider="deepseek",
            model="deepseek-chat",
            strategy="deepseek_service_intent_routing",
            error=None,
        ),
    )

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "明天8点叫我起来"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["service_state"] == "confirming"
    assert payload["debug"]["missing_slots"] == []
    assert payload["debug"]["collected_slots"]["wakeup_time"] == "明天8点"
    assert payload["debug"]["llm_provider"] == "deepseek"
    assert payload["debug"]["llm_model"] == "deepseek-chat"
    assert payload["debug"]["llm_error"] is None
    assert payload["debug"]["reply_strategy"].endswith("deepseek_service_intent_routing")
    assert "叫醒时间：明天8点" in payload["assistant_message"]


def test_service_execution_window_routes_to_manual_transfer_on_weekend(monkeypatch) -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    update_intent_response = client.put(
        f"/api/v1/service-config/intents/{deliver_intent['id']}",
        headers=auth_headers(),
        json={
            **deliver_intent,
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
        },
    )
    assert update_intent_response.status_code == 200

    weekend_now = datetime(2026, 4, 4, 10, 30, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(conversation_service, "_hotel_local_now", lambda: weekend_now)

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["service_state"] == "completed"
    assert payload["debug"]["reply_strategy"] == "service_fsm_deliver_items_manual_transfer_window"
    assert payload["debug"]["simulated_action"]["action_type"] == "manual_transfer_deliver_items"
    assert "转接" in payload["assistant_message"]


def test_service_execution_window_keeps_slot_collection_on_weekday(monkeypatch) -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    update_intent_response = client.put(
        f"/api/v1/service-config/intents/{deliver_intent['id']}",
        headers=auth_headers(),
        json={
            **deliver_intent,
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
        },
    )
    assert update_intent_response.status_code == 200

    weekday_now = datetime(2026, 4, 6, 10, 30, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(conversation_service, "_hotel_local_now", lambda: weekday_now)

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["service_state"] == "confirming"
    assert payload["debug"]["reply_strategy"] == "service_fsm_deliver_items"
    assert payload["debug"]["simulated_action"] is None
    assert "请确认" in payload["assistant_message"]


def test_fixed_time_invalid_service_intent_will_not_route_to_service(monkeypatch) -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    update_intent_response = client.put(
        f"/api/v1/service-config/intents/{deliver_intent['id']}",
        headers=auth_headers(),
        json={
            **deliver_intent,
            "validity_type": "fixed_time",
            "valid_from": "2026-04-01T00:00:00+08:00",
            "valid_to": "2026-04-02T23:59:00+08:00",
        },
    )
    assert update_intent_response.status_code == 200

    now_out_of_range = datetime(2026, 4, 4, 10, 30, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(conversation_service, "_hotel_local_now", lambda: now_out_of_range)

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] != "service"
    assert not str(payload["debug"]["reply_strategy"]).startswith("service_fsm_")


def test_cycle_time_valid_service_intent_can_route_to_service(monkeypatch) -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    update_intent_response = client.put(
        f"/api/v1/service-config/intents/{deliver_intent['id']}",
        headers=auth_headers(),
        json={
            **deliver_intent,
            "validity_type": "cycle_time",
            "valid_from": "2026-04-01T08:00:00+08:00",
            "valid_to": "2026-10-31T22:00:00+08:00",
        },
    )
    assert update_intent_response.status_code == 200

    now_in_cycle_range = datetime(2026, 4, 8, 10, 30, tzinfo=timezone(timedelta(hours=8)))
    monkeypatch.setattr(conversation_service, "_hotel_local_now", lambda: now_in_cycle_range)

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送两瓶水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["reply_strategy"] == "service_fsm_deliver_items"


def test_deliver_items_uses_guide_script_when_item_first_detected() -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    water_item = next(item for item in items_response.json()["items"] if item["item_name"] == "矿泉水")

    update_item_response = client.put(
        f"/api/v1/service-config/items/{water_item['id']}",
        headers=auth_headers(),
        json={
            **water_item,
            "guide_script": "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。",
            "option_values": [],
            "option_prompt": None,
        },
    )
    assert update_item_response.status_code == 200

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["assistant_message"] == "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。"
    assert payload["debug"]["slot_prompt_source"] == "item_guide_script"
    assert payload["debug"]["slot_prompt_slot_key"] == "quantity"
    assert payload["debug"]["service_state"] == "slot_filling"


def test_rag_knowledge_evidence_includes_chunk_tags() -> None:
    headers = auth_headers()
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=headers,
        files={
            "file": (
                "spa-rag-evidence.txt",
                "酒店设有SPA养生馆，位于二楼，营业时间10:00-22:00。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    response = client.post(
        "/api/v1/conversations/test",
        headers=headers,
        json={"user_message": "酒店有spa吗"},
    )
    assert response.status_code == 200
    payload = response.json()
    if payload["debug"]["source"] != "rag":
        pytest.skip("当前用例未命中 RAG，跳过标签证据断言。")

    evidences = payload["debug"]["knowledge_evidences"]
    assert evidences
    assert "标签：" in evidences[0]["content"]


def test_deliver_items_maps_water_variants_without_manual_aliases() -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    water_item = next(item for item in items_response.json()["items"] if item["item_name"] == "矿泉水")

    update_item_response = client.put(
        f"/api/v1/service-config/items/{water_item['id']}",
        headers=auth_headers(),
        json={
            **water_item,
            "item_name": "纯净水",
            "aliases": [],
            "guide_script": "好的，请问需要几瓶纯净水？",
            "option_values": [],
            "option_prompt": None,
        },
    )
    assert update_item_response.status_code == 200

    for utterance in ("给我送水", "给我送矿泉水", "给我送喝的"):
        response = client.post(
            "/api/v1/conversations/test",
            headers=auth_headers(),
            json={"user_message": utterance},
        )
        assert response.status_code == 200
        payload = response.json()

        assert payload["debug"]["matched_intent_type"] == "service"
        assert payload["debug"]["slot_prompt_slot_key"] == "quantity"
        assert payload["debug"]["slot_prompt_source"] == "item_guide_script"
        collected_items = payload["debug"]["collected_slots"]["items"]
        assert collected_items
        assert collected_items[0]["item_name"] == "纯净水"
        assert collected_items[0]["matched_alias"] in {
            "水",
            "矿泉水",
            "纯净水",
            "瓶装水",
            "饮用水",
            "喝的",
            "饮料",
            "饮品",
        }


def test_deliver_items_maps_hanger_colloquial_phrase_without_manual_aliases() -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    hanger_item = next((item for item in items_response.json()["items"] if item["item_name"] == "衣架"), None)
    if hanger_item is None:
        create_response = client.post(
            "/api/v1/service-config/items",
            headers=auth_headers(),
            json={
                "item_name": "衣架",
                "aliases": [],
                "guide_script": None,
                "option_values": [],
                "option_prompt": None,
                "default_quantity": 1,
                "max_quantity": 5,
                "over_limit_script": "抱歉，衣架单次最多可送 5 个。",
                "out_of_stock_script": "抱歉，当前衣架暂时缺货。",
                "is_enabled": True,
            },
        )
        assert create_response.status_code == 201
        hanger_item = create_response.json()
    else:
        update_response = client.put(
            f"/api/v1/service-config/items/{hanger_item['id']}",
            headers=auth_headers(),
            json={
                **hanger_item,
                "aliases": [],
                "guide_script": None,
                "option_values": [],
                "option_prompt": None,
            },
        )
        assert update_response.status_code == 200

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送衣服撑子"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    collected_items = payload["debug"]["collected_slots"]["items"]
    assert collected_items
    assert collected_items[0]["item_name"] == "衣架"
    assert "item_name" not in payload["debug"]["missing_slots"]


def test_deliver_items_maps_child_toiletry_colloquial_phrase_without_manual_aliases() -> None:
    create_response = client.post(
        "/api/v1/service-config/items",
        headers=auth_headers(),
        json={
            "item_name": "儿童牙具套装",
            "aliases": [],
            "guide_script": None,
            "option_values": [],
            "option_prompt": None,
            "default_quantity": 1,
            "max_quantity": 3,
            "over_limit_script": "抱歉，儿童牙具套装单次最多可送 3 份。",
            "out_of_stock_script": "抱歉，当前儿童牙具套装暂时缺货。",
            "is_enabled": True,
        },
    )
    assert create_response.status_code == 201

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送宝宝牙具"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    collected_items = payload["debug"]["collected_slots"]["items"]
    assert collected_items
    assert collected_items[0]["item_name"] == "儿童牙具套装"
    assert "item_name" not in payload["debug"]["missing_slots"]


def test_deliver_items_uses_guide_script_with_explicit_quantity_when_first_hit_mode() -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    water_item = next(item for item in items_response.json()["items"] if item["item_name"] == "矿泉水")

    update_item_response = client.put(
        f"/api/v1/service-config/items/{water_item['id']}",
        headers=auth_headers(),
        json={
            **water_item,
            "guide_script": "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。",
            "guide_trigger_mode": "first_hit_always",
            "option_values": [],
            "option_prompt": None,
        },
    )
    assert update_item_response.status_code == 200

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送1瓶矿泉水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["assistant_message"] == "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。"
    assert payload["debug"]["slot_prompt_source"] == "item_guide_script"
    assert payload["debug"]["slot_prompt_slot_key"] == "quantity"
    assert payload["debug"]["service_state"] == "slot_filling"


def test_deliver_items_skips_guide_script_with_explicit_quantity_when_missing_quantity_mode() -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    water_item = next(item for item in items_response.json()["items"] if item["item_name"] == "矿泉水")

    update_item_response = client.put(
        f"/api/v1/service-config/items/{water_item['id']}",
        headers=auth_headers(),
        json={
            **water_item,
            "guide_script": "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。",
            "guide_trigger_mode": "missing_quantity",
            "option_values": [],
            "option_prompt": None,
        },
    )
    assert update_item_response.status_code == 200

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送1瓶矿泉水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["service_state"] == "confirming"
    assert payload["debug"]["slot_prompt_source"] is None
    assert "矿泉水 x1" in payload["assistant_message"]
    assert "迷你吧" not in payload["assistant_message"]


def test_deliver_items_uses_option_prompt_when_option_not_selected() -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    battery_create_response = client.post(
        "/api/v1/service-config/items",
        headers=auth_headers(),
        json={
            "item_name": "电池",
            "aliases": ["五号电池", "七号电池"],
            "guide_script": None,
            "option_values": ["5号电池", "7号电池"],
            "option_prompt": "我们有{options}，请问您要哪一种？",
            "default_quantity": 2,
            "max_quantity": 4,
            "over_limit_script": "抱歉，电池单次最多可送 4 节。",
            "out_of_stock_script": "抱歉，当前电池暂时缺货。",
            "is_enabled": True,
        },
    )
    assert battery_create_response.status_code == 201

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送电池"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["assistant_message"] == "我们有5号电池、7号电池，请问您要哪一种？"
    assert payload["debug"]["slot_prompt_source"] == "item_option_prompt"
    assert payload["debug"]["slot_prompt_slot_key"] == "item_name"
    assert payload["debug"]["service_state"] == "slot_filling"


def test_deliver_items_requires_explicit_quantity_after_guide_script() -> None:
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    water_item = next(item for item in items_response.json()["items"] if item["item_name"] == "矿泉水")

    update_item_response = client.put(
        f"/api/v1/service-config/items/{water_item['id']}",
        headers=auth_headers(),
        json={
            **water_item,
            "guide_script": "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。",
            "guide_trigger_mode": "first_hit_always",
            "option_values": [],
            "option_prompt": None,
        },
    )
    assert update_item_response.status_code == 200

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送矿泉水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    assert first_payload["debug"]["service_state"] == "slot_filling"
    assert first_payload["debug"]["slot_prompt_slot_key"] == "quantity"

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "没有啊"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["service_state"] == "slot_filling"
    assert second_payload["debug"]["slot_prompt_slot_key"] == "quantity"
    assert "quantity" in second_payload["debug"]["missing_slots"]
    assert "数量" in second_payload["assistant_message"]


def test_deliver_items_accepts_quantity_only_follow_up_and_then_collects_optional_once() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送矿泉水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "2瓶"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    assert second_payload["debug"]["service_state"] == "slot_filling"
    assert second_payload["debug"]["slot_prompt_slot_key"] in {
        "delivery_method",
        "delivery_time",
        "placement_location",
        "target_room_number",
    }
    assert second_payload["debug"]["slot_prompt_slot_key"] != "quantity"
    assert "可选" in second_payload["assistant_message"]
    assert second_payload["debug"]["collected_slots"]["items"][0]["quantity"] == 2
    assert second_payload["debug"]["collected_slots"]["items"][0]["quantity_explicit"] is True


def test_deliver_items_collects_optional_slots_sequentially_and_completion_includes_them() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    slot_by_key = {item["slot_key"]: item for item in slots_response.json()["items"]}
    assert "delivery_time" in slot_by_key
    assert "placement_location" in slot_by_key

    bindings_response = client.get("/api/v1/service-config/bindings", headers=auth_headers())
    assert bindings_response.status_code == 200
    binding_items = bindings_response.json()["items"]

    def ensure_optional_binding(slot_key: str, display_order: int) -> None:
        slot_id = slot_by_key[slot_key]["id"]
        existing = next(
            (
                item
                for item in binding_items
                if item["service_intent_id"] == deliver_intent["id"] and item["slot_id"] == slot_id
            ),
            None,
        )
        if existing is None:
            create_response = client.post(
                "/api/v1/service-config/bindings",
                headers=auth_headers(),
                json={
                    "service_intent_id": deliver_intent["id"],
                    "slot_id": slot_id,
                    "display_order": display_order,
                    "is_required": False,
                    "override_default_value": None,
                    "override_follow_up_prompt": None,
                    "override_clarify_prompt": None,
                    "override_validation_rules": [],
                    "is_enabled": True,
                },
            )
            assert create_response.status_code == 201
            return

        update_response = client.put(
            f"/api/v1/service-config/bindings/{existing['id']}",
            headers=auth_headers(),
            json={
                **existing,
                "display_order": display_order,
                "is_required": False,
                "is_enabled": True,
            },
        )
        assert update_response.status_code == 200

    ensure_optional_binding("delivery_time", 4)
    ensure_optional_binding("placement_location", 5)

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送矿泉水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    assert first_payload["debug"]["service_state"] == "slot_filling"
    assert first_payload["debug"]["slot_prompt_slot_key"] == "quantity"

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "2瓶"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()
    assert second_payload["debug"]["service_state"] == "slot_filling"
    assert second_payload["debug"]["slot_prompt_slot_key"] == "delivery_method"

    third_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "人工"},
    )
    assert third_response.status_code == 200
    third_payload = third_response.json()
    assert third_payload["debug"]["service_state"] == "slot_filling"
    assert third_payload["debug"]["slot_prompt_slot_key"] == "delivery_time"

    fourth_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "半个小时后"},
    )
    assert fourth_response.status_code == 200
    fourth_payload = fourth_response.json()
    assert fourth_payload["debug"]["service_state"] == "slot_filling"
    assert fourth_payload["debug"]["slot_prompt_slot_key"] == "placement_location"
    assert fourth_payload["debug"]["collected_slots"]["delivery_time"] == "半个小时后"

    fifth_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "门口"},
    )
    assert fifth_response.status_code == 200
    fifth_payload = fifth_response.json()
    assert fifth_payload["debug"]["service_state"] == "confirming"
    assert "矿泉水 x2" in fifth_payload["assistant_message"]
    assert "配送方式：人工" in fifth_payload["assistant_message"]
    assert "配送时间：半个小时后" in fifth_payload["assistant_message"]
    assert "放置位置：门口" in fifth_payload["assistant_message"]

    confirm_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "确认"},
    )
    assert confirm_response.status_code == 200
    confirm_payload = confirm_response.json()
    assert confirm_payload["debug"]["service_state"] == "completed"
    assert "配送方式：人工" in confirm_payload["assistant_message"]
    assert "配送时间：半个小时后" in confirm_payload["assistant_message"]
    assert "放置位置：门口" in confirm_payload["assistant_message"]


def test_deliver_items_optional_skip_moves_to_next_optional_slot() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    slot_by_key = {item["slot_key"]: item for item in slots_response.json()["items"]}
    assert "delivery_time" in slot_by_key
    assert "placement_location" in slot_by_key

    bindings_response = client.get("/api/v1/service-config/bindings", headers=auth_headers())
    assert bindings_response.status_code == 200
    binding_items = bindings_response.json()["items"]

    def ensure_optional_binding(slot_key: str, display_order: int) -> None:
        slot_id = slot_by_key[slot_key]["id"]
        existing = next(
            (
                item
                for item in binding_items
                if item["service_intent_id"] == deliver_intent["id"] and item["slot_id"] == slot_id
            ),
            None,
        )
        if existing is None:
            create_response = client.post(
                "/api/v1/service-config/bindings",
                headers=auth_headers(),
                json={
                    "service_intent_id": deliver_intent["id"],
                    "slot_id": slot_id,
                    "display_order": display_order,
                    "is_required": False,
                    "override_default_value": None,
                    "override_follow_up_prompt": None,
                    "override_clarify_prompt": None,
                    "override_validation_rules": [],
                    "is_enabled": True,
                },
            )
            assert create_response.status_code == 201
            return

        update_response = client.put(
            f"/api/v1/service-config/bindings/{existing['id']}",
            headers=auth_headers(),
            json={
                **existing,
                "display_order": display_order,
                "is_required": False,
                "is_enabled": True,
            },
        )
        assert update_response.status_code == 200

    ensure_optional_binding("delivery_time", 4)
    ensure_optional_binding("placement_location", 5)

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送矿泉水"},
    )
    assert first_response.status_code == 200
    session_id = first_response.json()["session"]["id"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "2瓶"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()
    assert second_payload["debug"]["slot_prompt_slot_key"] == "delivery_method"

    third_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "跳过"},
    )
    assert third_response.status_code == 200
    third_payload = third_response.json()
    assert third_payload["debug"]["service_state"] == "slot_filling"
    assert third_payload["debug"]["slot_prompt_slot_key"] == "delivery_time"

    fourth_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "跳过"},
    )
    assert fourth_response.status_code == 200
    fourth_payload = fourth_response.json()
    assert fourth_payload["debug"]["service_state"] == "slot_filling"
    assert fourth_payload["debug"]["slot_prompt_slot_key"] == "placement_location"

    fifth_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "跳过"},
    )
    assert fifth_response.status_code == 200
    fifth_payload = fifth_response.json()
    assert fifth_payload["debug"]["service_state"] == "confirming"
    assert "请确认" in fifth_payload["assistant_message"]


def test_deliver_items_caps_quantity_to_max_when_user_accepts_after_over_limit() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送纯净水"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    assert first_payload["debug"]["slot_prompt_source"] in {"item_guide_script", "template_follow_up:deliver_items.quantity"}

    over_limit_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "10瓶"},
    )
    assert over_limit_response.status_code == 200
    over_limit_payload = over_limit_response.json()
    assert over_limit_payload["debug"]["slot_prompt_slot_key"] == "quantity"
    assert over_limit_payload["debug"]["slot_prompt_source"] == "item_over_limit_script"
    assert over_limit_payload["debug"]["clarification_reason"] == "rule_validation_failed"
    assert "最多" in over_limit_payload["assistant_message"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "好的，也可以"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()

    quantity_after_cap = second_payload["debug"]["collected_slots"]["items"][0]["quantity"]
    max_quantity = second_payload["debug"]["collected_slots"]["items"][0]["max_quantity"]
    assert quantity_after_cap == max_quantity
    assert second_payload["assistant_message"] != over_limit_payload["assistant_message"]
    assert second_payload["debug"]["slot_prompt_slot_key"] != "quantity"


def test_repair_accepts_simple_yes_for_allow_entry_and_optional_can_skip() -> None:
    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "空调不制热"},
    )
    assert first_response.status_code == 200
    first_payload = first_response.json()
    session_id = first_payload["session"]["id"]
    assert first_payload["debug"]["service_state"] == "slot_filling"
    assert "allow_entry" in first_payload["debug"]["missing_slots"]

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"session_id": session_id, "user_message": "是"},
    )
    assert second_response.status_code == 200
    second_payload = second_response.json()
    assert second_payload["debug"]["service_state"] in {"slot_filling", "confirming"}
    assert second_payload["debug"]["collected_slots"]["allow_entry"] == "是"
    if second_payload["debug"]["service_state"] == "slot_filling":
        assert second_payload["debug"]["slot_prompt_slot_key"] == "request_time"
        assert "可选" in second_payload["assistant_message"]

        third_response = client.post(
            "/api/v1/conversations/test",
            headers=auth_headers(),
            json={"session_id": session_id, "user_message": "跳过"},
        )
        assert third_response.status_code == 200
        third_payload = third_response.json()
        assert third_payload["debug"]["service_state"] == "confirming"
        assert "请确认" in third_payload["assistant_message"]
    else:
        assert "请确认" in second_payload["assistant_message"]


def test_custom_item_intent_with_template_slots_can_trigger_guide_script() -> None:
    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    deliver_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    disable_deliver_response = client.put(
        f"/api/v1/service-config/intents/{deliver_intent['id']}",
        headers=auth_headers(),
        json={**deliver_intent, "is_enabled": False},
    )
    assert disable_deliver_response.status_code == 200

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    slot_by_key = {item["slot_key"]: item for item in slots_response.json()["items"]}
    assert "item_name" in slot_by_key
    assert "quantity" in slot_by_key

    create_intent_response = client.post(
        "/api/v1/service-config/intents",
        headers=auth_headers(),
        json={
            "intent_code": "custom_item_delivery",
            "intent_name": "运送物品",
            "description": "导入后的服务意图编码并非 deliver_items。",
            "example_utterances": ["我要运送物品"],
            "priority": 18,
            "confirmation_template": "好的，已为您记录 {summary}，请确认是否这样安排。",
            "completion_template": "好的，{summary} 已为您安排，请稍候。",
            "more_help_template": "请问还需要其他帮助吗？",
            "cancel_template": "好的，本次需求已取消。",
            "action_type": "broadcast",
            "manual_transfer_round": None,
            "transfer_target_name": None,
            "transfer_target_number": None,
            "work_order_type_id": None,
            "validity_type": "permanent",
            "valid_from": None,
            "valid_to": None,
            "execution_windows": [],
            "is_enabled": True,
        },
    )
    assert create_intent_response.status_code == 201
    custom_intent_id = create_intent_response.json()["id"]

    bind_item_name_response = client.post(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        json={
            "service_intent_id": custom_intent_id,
            "slot_id": slot_by_key["item_name"]["id"],
            "display_order": 1,
            "is_required": True,
            "override_default_value": None,
            "override_follow_up_prompt": None,
            "override_clarify_prompt": None,
            "override_validation_rules": [],
            "is_enabled": True,
        },
    )
    assert bind_item_name_response.status_code == 201

    bind_quantity_response = client.post(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        json={
            "service_intent_id": custom_intent_id,
            "slot_id": slot_by_key["quantity"]["id"],
            "display_order": 2,
            "is_required": True,
            "override_default_value": None,
            "override_follow_up_prompt": None,
            "override_clarify_prompt": None,
            "override_validation_rules": [],
            "is_enabled": True,
        },
    )
    assert bind_quantity_response.status_code == 201

    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert items_response.status_code == 200
    water_item = next(item for item in items_response.json()["items"] if item["item_name"] == "矿泉水")

    update_item_response = client.put(
        f"/api/v1/service-config/items/{water_item['id']}",
        headers=auth_headers(),
        json={
            **water_item,
            "guide_script": "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。",
            "guide_trigger_mode": "first_hit_always",
            "option_values": [],
            "option_prompt": None,
        },
    )
    assert update_item_response.status_code == 200

    response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "给我送1瓶矿泉水"},
    )
    assert response.status_code == 200
    payload = response.json()

    assert payload["debug"]["matched_intent_type"] == "service"
    assert payload["debug"]["matched_intent"] == "运送物品"
    assert payload["assistant_message"] == "矿泉水一般在迷你吧，您可以先看一下，没有我再安排送。"
    assert payload["debug"]["slot_prompt_source"] == "item_guide_script"
    assert payload["debug"]["slot_prompt_slot_key"] == "quantity"
    assert payload["debug"]["service_state"] == "slot_filling"
