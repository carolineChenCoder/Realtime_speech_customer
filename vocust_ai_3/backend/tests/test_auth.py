from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_login_success() -> None:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["access_token"]
    assert payload["user"]["email"] == "demo@vocust.ai"
    assert "knowledge:manage" in payload["user"]["permissions"]
    assert len(payload["hotels"]) >= 1


def test_login_failure() -> None:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "wrong@vocust.ai", "password": "wrong"},
    )

    assert response.status_code == 401


def test_get_me_success() -> None:
    login_response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )
    token = login_response.json()["access_token"]

    response = client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["current_hotel"]["code"] == "demo-hotel"


def test_list_hotels_success() -> None:
    login_response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )
    token = login_response.json()["access_token"]

    response = client.get(
        "/api/v1/hotels",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 3
