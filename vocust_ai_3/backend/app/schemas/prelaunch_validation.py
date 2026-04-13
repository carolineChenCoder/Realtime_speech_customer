from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.conversation import ConversationIntentType, ConversationSource


class BatchTestTaskStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class BatchTestParseError(BaseModel):
    row_number: int
    message: str


class BatchTestCaseResultRead(BaseModel):
    id: str
    task_id: str
    row_number: int
    question: str
    expected_reply: str | None = None
    expected_intent: str | None = None
    expected_intent_type: str | None = None
    expected_source: str | None = None
    expected_slots: dict[str, Any] | None = None
    actual_reply: str | None = None
    actual_intent: str | None = None
    actual_intent_type: ConversationIntentType | None = None
    actual_source: ConversationSource | None = None
    actual_slots: dict[str, Any] = Field(default_factory=dict)
    actual_missing_slots: list[str] = Field(default_factory=list)
    session_id: str | None = None
    turn_count: int = 0
    auto_completed_turns: int = 0
    reply_match: bool | None = None
    intent_match: bool | None = None
    intent_type_match: bool | None = None
    source_match: bool | None = None
    slots_match: bool | None = None
    overall_match: bool | None = None
    error_message: str | None = None
    created_at: datetime


class BatchTestTaskRead(BaseModel):
    id: str
    hotel_code: str
    file_name: str
    status: BatchTestTaskStatus
    total_cases: int
    executed_cases: int
    passed_cases: int
    failed_cases: int
    unjudged_cases: int
    parse_error_count: int = 0
    created_at: datetime
    completed_at: datetime | None = None


class BatchTestTaskListResponse(BaseModel):
    items: list[BatchTestTaskRead]
    total: int


class BatchTestTaskDetailRead(BatchTestTaskRead):
    parse_errors: list[BatchTestParseError] = Field(default_factory=list)
    case_results: list[BatchTestCaseResultRead] = Field(default_factory=list)


class BatchTestTaskRecord(BatchTestTaskRead):
    pass


class BatchTestCaseResultRecord(BatchTestCaseResultRead):
    pass


def build_batch_test_task_record(
    hotel_code: str,
    *,
    file_name: str,
    total_cases: int,
    parse_error_count: int = 0,
) -> BatchTestTaskRecord:
    now = datetime.now(UTC)
    return BatchTestTaskRecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        file_name=file_name,
        status=BatchTestTaskStatus.RUNNING,
        total_cases=total_cases,
        executed_cases=0,
        passed_cases=0,
        failed_cases=0,
        unjudged_cases=0,
        parse_error_count=parse_error_count,
        created_at=now,
        completed_at=None,
    )

