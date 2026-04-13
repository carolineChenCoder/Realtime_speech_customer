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


def test_list_intents() -> None:
    response = client.get("/api/v1/intents", headers=auth_headers())
    assert response.status_code == 200
    assert response.json()["total"] >= 1


def test_create_and_delete_intent() -> None:
    create_response = client.post(
        "/api/v1/intents",
        headers=auth_headers(),
        json={
            "intent_name": "开发态咨询",
            "intent_type": "custom",
            "description": "测试意图",
            "example_utterances": ["测试一下"],
            "priority": 99,
            "confidence_threshold": 60,
            "handler_type": "consultation",
            "is_enabled": True,
        },
    )
    assert create_response.status_code == 201
    intent_id = create_response.json()["id"]

    delete_response = client.delete(f"/api/v1/intents/{intent_id}", headers=auth_headers())
    assert delete_response.status_code == 204

