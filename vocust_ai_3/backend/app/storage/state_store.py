from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from app.core.config import settings


class RuntimeStateStore:
    def __init__(self, *, backend: str, sqlite_path: str) -> None:
        self._backend = backend
        self._sqlite_path = Path(sqlite_path)
        self._lock = threading.RLock()
        self._memory_store: dict[tuple[str, str], Any] = {}

        self._sqlite_conn: sqlite3.Connection | None = None
        if self._backend == "sqlite":
            self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._sqlite_path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_state (
                    namespace TEXT NOT NULL,
                    state_key TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(namespace, state_key)
                )
                """
            )
            conn.commit()
            self._sqlite_conn = conn

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_persistent(self) -> bool:
        return self._backend == "sqlite"

    def load_json(self, namespace: str, state_key: str, *, default: Any = None) -> Any:
        with self._lock:
            if self._backend == "sqlite":
                if self._sqlite_conn is None:
                    return default
                cursor = self._sqlite_conn.execute(
                    "SELECT payload FROM runtime_state WHERE namespace = ? AND state_key = ?",
                    (namespace, state_key),
                )
                row = cursor.fetchone()
                if row is None:
                    return default
                payload_text = row[0]
                try:
                    return json.loads(payload_text)
                except Exception:
                    return default

            return self._memory_store.get((namespace, state_key), default)

    def save_json(self, namespace: str, state_key: str, payload: Any) -> None:
        with self._lock:
            if self._backend == "sqlite":
                if self._sqlite_conn is None:
                    return
                payload_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                self._sqlite_conn.execute(
                    """
                    INSERT INTO runtime_state(namespace, state_key, payload, updated_at)
                    VALUES(?, ?, ?, ?)
                    ON CONFLICT(namespace, state_key)
                    DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at
                    """,
                    (
                        namespace,
                        state_key,
                        payload_text,
                        datetime.now(UTC).isoformat(),
                    ),
                )
                self._sqlite_conn.commit()
                return

            self._memory_store[(namespace, state_key)] = payload

    def delete(self, namespace: str, state_key: str) -> None:
        with self._lock:
            if self._backend == "sqlite":
                if self._sqlite_conn is None:
                    return
                self._sqlite_conn.execute(
                    "DELETE FROM runtime_state WHERE namespace = ? AND state_key = ?",
                    (namespace, state_key),
                )
                self._sqlite_conn.commit()
                return

            self._memory_store.pop((namespace, state_key), None)

    def close(self) -> None:
        with self._lock:
            if self._sqlite_conn is not None:
                self._sqlite_conn.close()
                self._sqlite_conn = None


_STATE_STORE: RuntimeStateStore | None = None
_STATE_STORE_LOCK = threading.Lock()


def get_state_store() -> RuntimeStateStore:
    global _STATE_STORE
    with _STATE_STORE_LOCK:
        if _STATE_STORE is None:
            _STATE_STORE = RuntimeStateStore(
                backend=settings.resolved_state_store_backend,
                sqlite_path=settings.resolved_state_store_sqlite_path,
            )
        return _STATE_STORE


def model_dump_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {str(key): model_dump_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [model_dump_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value

