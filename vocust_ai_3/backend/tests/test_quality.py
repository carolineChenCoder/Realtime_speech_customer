from datetime import UTC, datetime, timedelta
import time

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def auth_headers() -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}", "X-Hotel-Code": "demo-hotel"}


def wait_quality_task_done(task_id: str, *, timeout_seconds: float = 30.0) -> dict:
    headers = auth_headers()
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        detail_response = client.get(f"/api/v1/quality/tasks/{task_id}", headers=headers)
        assert detail_response.status_code == 200
        payload = detail_response.json()
        if payload["status"] in {"completed", "failed"}:
            return payload
        time.sleep(0.2)

    raise AssertionError(f"quality task {task_id} did not finish in {timeout_seconds} seconds")


def test_create_knowledge_quality_task() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "quality-faq.txt",
                "泳池开放时间：泳池每天早上 8 点到晚上 10 点开放。",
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

    create_response = client.post(
        "/api/v1/quality/tasks",
        headers=auth_headers(),
        json={"task_type": "knowledge_audit", "task_name": "知识质检回归"},
    )

    assert create_response.status_code == 201
    payload = create_response.json()
    task_id = payload["id"]

    assert payload["status"] == "completed"
    assert payload["task_type"] == "knowledge_audit"
    assert payload["summary"]["metrics"]["pending_draft_count"] >= 1
    assert payload["finding_count"] >= 1

    detail_response = client.get(f"/api/v1/quality/tasks/{task_id}", headers=auth_headers())
    assert detail_response.status_code == 200
    detail_payload = detail_response.json()

    categories = {item["category"] for item in detail_payload["findings"]}
    assert "pending_draft" in categories


def test_create_session_quality_task() -> None:
    session_started_from = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    session_started_to = (datetime.now(UTC) + timedelta(hours=1)).isoformat()

    fallback_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "我要预订一间测试豪华套房"},
    )
    assert fallback_response.status_code == 200

    service_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "空调不制冷，快来修一下"},
    )
    assert service_response.status_code == 200
    assert service_response.json()["debug"]["service_state"] == "slot_filling"

    create_response = client.post(
        "/api/v1/quality/tasks",
        headers=auth_headers(),
        json={
            "task_type": "session_audit",
            "task_name": "会话质检回归",
            "session_started_from": session_started_from,
            "session_started_to": session_started_to,
        },
    )

    assert create_response.status_code == 201
    payload = create_response.json()
    task_id = payload["id"]

    assert payload["status"] == "completed"
    assert payload["task_type"] == "session_audit"
    assert payload["session_started_from"] is not None
    assert payload["session_started_to"] is not None
    assert payload["summary"]["metrics"]["session_total"] >= 2
    assert "avg_answer_accuracy_score" in payload["summary"]["metrics"]
    assert "knowledge_gap_turn_count" in payload["summary"]["metrics"]

    detail_response = client.get(f"/api/v1/quality/tasks/{task_id}", headers=auth_headers())
    assert detail_response.status_code == 200
    detail_payload = detail_response.json()
    categories = {item["category"] for item in detail_payload["findings"]}
    session_rows = detail_payload["session_audit_rows"]
    opportunities = detail_payload["business_opportunities"]
    opportunity_summary = detail_payload["business_opportunity_summary"]

    assert "fallback_session" in categories
    assert "unresolved_service" in categories
    assert "knowledge_gap" in categories
    assert len(session_rows) >= 1
    assert session_rows[0]["session_id"]
    assert "question" in session_rows[0]
    assert "assistant_reply" in session_rows[0]
    assert "recognized_intent" in session_rows[0]
    assert "root_cause_code" in session_rows[0]
    assert "root_cause_analysis" in session_rows[0]
    assert len(opportunities) >= 1
    assert opportunity_summary["total_count"] >= 1
    assert opportunity_summary["category_count"] >= 1
    assert len(opportunity_summary["category_breakdown"]) >= 1
    assert opportunities[0]["session_id"]
    assert opportunities[0]["opportunity_type"]
    assert isinstance(opportunities[0]["confidence"], float)


def test_create_uncovered_cluster_task_and_convert_cluster_to_draft() -> None:
    repeated_question = "我要预订一间测试总统套房"

    first_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": repeated_question},
    )
    assert first_response.status_code == 200

    second_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": repeated_question},
    )
    assert second_response.status_code == 200

    create_response = client.post(
        "/api/v1/quality/tasks",
        headers=auth_headers(),
        json={"task_type": "uncovered_cluster", "task_name": "未覆盖聚类回归"},
    )
    assert create_response.status_code == 201
    payload = create_response.json()

    assert payload["status"] == "completed"
    assert payload["task_type"] == "uncovered_cluster"
    assert payload["summary"]["metrics"]["cluster_count"] >= 1
    assert "llm_gap_case_count" in payload["summary"]["metrics"]

    cluster_list_response = client.get("/api/v1/quality/clusters", headers=auth_headers())
    assert cluster_list_response.status_code == 200
    cluster_payload = cluster_list_response.json()

    target_cluster = next(
        item
        for item in cluster_payload["items"]
        if repeated_question in item["sample_questions"]
    )

    assert target_cluster["ask_count"] >= 2
    assert target_cluster["suggested_question"]

    convert_response = client.post(
        f"/api/v1/quality/clusters/{target_cluster['id']}/convert-to-draft",
        headers=auth_headers(),
    )
    assert convert_response.status_code == 200
    convert_payload = convert_response.json()

    assert convert_payload["cluster"]["coverage_status"] == "converted_to_draft"
    assert convert_payload["draft"]["question"] == target_cluster["suggested_question"]

    drafts_response = client.get("/api/v1/knowledge/drafts", headers=auth_headers())
    assert drafts_response.status_code == 200
    assert any(item["id"] == convert_payload["draft"]["id"] for item in drafts_response.json()["items"])


def test_create_session_quality_task_async() -> None:
    convo_response = client.post(
        "/api/v1/conversations/test",
        headers=auth_headers(),
        json={"user_message": "我想预订一间测试房型"},
    )
    assert convo_response.status_code == 200

    create_response = client.post(
        "/api/v1/quality/tasks",
        headers=auth_headers(),
        json={
            "task_type": "session_audit",
            "task_name": "会话质检异步回归",
            "run_async": True,
        },
    )
    assert create_response.status_code == 201
    payload = create_response.json()
    assert payload["task_type"] == "session_audit"
    assert payload["status"] in {"running", "pending", "completed"}

    if payload["status"] in {"running", "pending"}:
        final_payload = wait_quality_task_done(payload["id"])
    else:
        detail_response = client.get(f"/api/v1/quality/tasks/{payload['id']}", headers=auth_headers())
        assert detail_response.status_code == 200
        final_payload = detail_response.json()

    assert final_payload["status"] == "completed"
    assert "session_audit_rows" in final_payload
