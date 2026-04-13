import os
from pathlib import Path
import sys
from typing import Literal
from functools import lru_cache

from pydantic import computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_ENV_FILE = _BACKEND_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(_BACKEND_ENV_FILE,),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Hotel AI Service Platform"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    backend_cors_origins: str = "http://localhost:5173"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "vocust_ai"
    postgres_user: str = "vocust"
    postgres_password: str = "vocust"
    database_url: str | None = None

    redis_url: str = "redis://localhost:6379/0"

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "hotel-knowledge"
    minio_secure: bool = False

    llm_provider: Literal["deepseek", "disabled"] = "deepseek"
    llm_timeout_seconds: float = 20.0
    llm_retry_max_attempts: int = 3
    llm_retry_backoff_seconds: float = 0.6
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    knowledge_extract_provider: Literal["deepseek", "auto"] = "deepseek"
    deepseek_extraction_model: str = "deepseek-reasoner"

    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_model: str = "gpt-4.1-mini"

    embedding_provider: Literal["local", "bailian"] = "local"
    embedding_timeout_seconds: float = 6.0
    embedding_retry_max_attempts: int = 2
    embedding_retry_backoff_seconds: float = 0.4
    local_embedding_model_path: str = "models/bge-small-zh-v1.5"
    local_embedding_batch_size: int = 16
    bailian_api_key: str = ""
    bailian_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    bailian_embedding_model: str = "text-embedding-v4"
    bailian_embedding_dimension: int = 768
    bailian_embedding_batch_size: int = 24

    default_hotel_code: str = "demo-hotel"
    state_store_backend: Literal["auto", "memory", "sqlite"] = "auto"
    state_store_sqlite_path: str = "data/state_store.sqlite3"
    jwt_secret_key: str = "dev-secret-change-me-with-at-least-32-bytes"
    jwt_algorithm: str = "HS256"
    dev_auth_email: str = "demo@vocust.ai"
    dev_auth_password: str = "Demo@123456"
    dev_auth_display_name: str = "演示管理员"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sqlalchemy_database_url(self) -> str:
        if self.database_url:
            return self.database_url

        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.backend_cors_origins.split(",") if origin.strip()]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def resolved_state_store_backend(self) -> Literal["memory", "sqlite"]:
        if self.state_store_backend in {"memory", "sqlite"}:
            return self.state_store_backend

        if self.app_env == "test":
            return "memory"

        if "pytest" in sys.modules or os.getenv("PYTEST_CURRENT_TEST"):
            return "memory"

        return "sqlite"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def resolved_state_store_sqlite_path(self) -> str:
        raw_path = Path(self.state_store_sqlite_path).expanduser()
        if raw_path.is_absolute():
            return str(raw_path)

        backend_root = Path(__file__).resolve().parents[2]
        return str((backend_root / raw_path).resolve())


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
