import pytest

from app.core.config import settings


@pytest.fixture(autouse=True)
def disable_live_gemini_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "")
