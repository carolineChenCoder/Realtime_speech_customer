from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.knowledge import DraftRead


class QualityTaskType(StrEnum):
    KNOWLEDGE_AUDIT = "knowledge_audit"
    SESSION_AUDIT = "session_audit"
    UNCOVERED_CLUSTER = "uncovered_cluster"


class QualityTaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class QualityFindingSeverity(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class QualityFindingCategory(StrEnum):
    DUPLICATE_QUESTION = "duplicate_question"
    PENDING_DRAFT = "pending_draft"
    SHORT_ANSWER = "short_answer"
    INACTIVE_KNOWLEDGE = "inactive_knowledge"
    EXPIRED_KNOWLEDGE = "expired_knowledge"
    FALLBACK_SESSION = "fallback_session"
    CLARIFICATION_OVERUSE = "clarification_overuse"
    UNRESOLVED_SERVICE = "unresolved_service"
    DOCUMENT_DRAFT_HIT = "document_draft_hit"
    ANSWER_ACCURACY_RISK = "answer_accuracy_risk"
    INTENT_RECOGNITION_RISK = "intent_recognition_risk"
    SLOT_EXTRACTION_RISK = "slot_extraction_risk"
    HUMANIZATION_RISK = "humanization_risk"
    KNOWLEDGE_GAP = "knowledge_gap"
    UNCOVERED_CLUSTER = "uncovered_cluster"


class ClusterCoverageStatus(StrEnum):
    OPEN = "open"
    CONVERTED_TO_DRAFT = "converted_to_draft"


class QualityBusinessOpportunityType(StrEnum):
    ROOM_BOOKING = "room_booking"
    CATERING_ORDER = "catering_order"
    ROOM_UPGRADE = "room_upgrade"
    STAY_EXTENSION = "stay_extension"
    TRANSPORT_SERVICE = "transport_service"
    LAUNDRY_SERVICE = "laundry_service"
    COMPLAINT_RECOVERY = "complaint_recovery"
    MANUAL_FOLLOWUP = "manual_followup"
    OTHER = "other"


class QualityTaskCreate(BaseModel):
    task_type: QualityTaskType
    task_name: str | None = Field(default=None, max_length=128)
    scope_note: str | None = Field(default=None, max_length=255)
    session_started_from: datetime | None = None
    session_started_to: datetime | None = None
    run_async: bool = False


class QualityTaskSummary(BaseModel):
    total_findings: int = 0
    high_severity_count: int = 0
    medium_severity_count: int = 0
    low_severity_count: int = 0
    metrics: dict[str, Any] = Field(default_factory=dict)


class QualityFindingRead(BaseModel):
    id: str
    task_id: str
    category: QualityFindingCategory
    severity: QualityFindingSeverity
    subject_type: str
    subject_id: str | None = None
    subject_name: str | None = None
    title: str
    detail: str
    suggestion: str
    evidence: list[str] = Field(default_factory=list)


class SessionAuditRowRead(BaseModel):
    id: str
    task_id: str
    session_id: str
    question: str
    assistant_reply: str
    recognized_intent: str
    intent_is_correct: bool
    extracted_slots: dict[str, Any] = Field(default_factory=dict)
    slot_is_correct: bool | None = None
    vector_retrieval_knowledge: list[str] = Field(default_factory=list)
    vector_retrieval_is_correct: bool | None = None
    root_cause_code: str
    root_cause_analysis: str


class QualityBusinessOpportunityRead(BaseModel):
    id: str
    task_id: str
    session_id: str
    turn_id: str | None = None
    opportunity_type: QualityBusinessOpportunityType
    opportunity_name: str
    confidence: float = Field(ge=0, le=1)
    reason: str
    suggested_action: str
    source_turn_question: str
    source_turn_reply: str
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_strategy: str
    llm_error: str | None = None


class QualityBusinessOpportunityCategorySummaryRead(BaseModel):
    opportunity_type: QualityBusinessOpportunityType
    opportunity_name: str
    count: int = 0
    session_ids: list[str] = Field(default_factory=list)


class QualityBusinessOpportunitySummaryRead(BaseModel):
    total_count: int = 0
    category_count: int = 0
    category_breakdown: list[QualityBusinessOpportunityCategorySummaryRead] = Field(default_factory=list)
    summary_text: str = "本次质检暂未识别到明确商机。"


class QualityTaskRead(BaseModel):
    id: str
    hotel_code: str
    task_type: QualityTaskType
    task_name: str
    status: QualityTaskStatus
    scope_note: str | None = None
    session_started_from: datetime | None = None
    session_started_to: datetime | None = None
    summary: QualityTaskSummary = Field(default_factory=QualityTaskSummary)
    finding_count: int = 0
    created_at: datetime
    completed_at: datetime | None = None


class QualityTaskListResponse(BaseModel):
    items: list[QualityTaskRead]
    total: int


class QualityTaskDetailRead(QualityTaskRead):
    findings: list[QualityFindingRead] = Field(default_factory=list)
    session_audit_rows: list[SessionAuditRowRead] = Field(default_factory=list)
    business_opportunities: list[QualityBusinessOpportunityRead] = Field(default_factory=list)
    business_opportunity_summary: QualityBusinessOpportunitySummaryRead = Field(
        default_factory=QualityBusinessOpportunitySummaryRead
    )


class QualityTaskRecord(QualityTaskRead):
    pass


class QualityFindingRecord(QualityFindingRead):
    pass


class QualityBusinessOpportunityRecord(QualityBusinessOpportunityRead):
    pass


def build_quality_task_record(
    hotel_code: str,
    *,
    task_type: QualityTaskType,
    task_name: str,
    scope_note: str | None = None,
    session_started_from: datetime | None = None,
    session_started_to: datetime | None = None,
) -> QualityTaskRecord:
    now = datetime.now(UTC)
    return QualityTaskRecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        task_type=task_type,
        task_name=task_name,
        status=QualityTaskStatus.PENDING,
        scope_note=scope_note,
        session_started_from=session_started_from,
        session_started_to=session_started_to,
        summary=QualityTaskSummary(),
        finding_count=0,
        created_at=now,
        completed_at=None,
    )


def build_quality_finding_record(
    *,
    task_id: str,
    category: QualityFindingCategory,
    severity: QualityFindingSeverity,
    subject_type: str,
    subject_id: str | None,
    subject_name: str | None,
    title: str,
    detail: str,
    suggestion: str,
    evidence: list[str] | None = None,
) -> QualityFindingRecord:
    return QualityFindingRecord(
        id=str(uuid4()),
        task_id=task_id,
        category=category,
        severity=severity,
        subject_type=subject_type,
        subject_id=subject_id,
        subject_name=subject_name,
        title=title,
        detail=detail,
        suggestion=suggestion,
        evidence=evidence or [],
    )


def build_quality_business_opportunity_record(
    *,
    task_id: str,
    session_id: str,
    turn_id: str | None,
    opportunity_type: QualityBusinessOpportunityType,
    opportunity_name: str,
    confidence: float,
    reason: str,
    suggested_action: str,
    source_turn_question: str,
    source_turn_reply: str,
    llm_provider: str | None,
    llm_model: str | None,
    llm_strategy: str,
    llm_error: str | None,
) -> QualityBusinessOpportunityRecord:
    return QualityBusinessOpportunityRecord(
        id=str(uuid4()),
        task_id=task_id,
        session_id=session_id,
        turn_id=turn_id,
        opportunity_type=opportunity_type,
        opportunity_name=opportunity_name,
        confidence=max(0.0, min(1.0, confidence)),
        reason=reason,
        suggested_action=suggested_action,
        source_turn_question=source_turn_question,
        source_turn_reply=source_turn_reply,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_strategy=llm_strategy,
        llm_error=llm_error,
    )


class UncoveredClusterRead(BaseModel):
    id: str
    hotel_code: str
    task_id: str
    cluster_key: str
    cluster_type: str
    suggested_question: str
    suggested_answer: str
    ask_count: int
    sample_questions: list[str] = Field(default_factory=list)
    session_ids: list[str] = Field(default_factory=list)
    source_reasons: list[str] = Field(default_factory=list)
    coverage_status: ClusterCoverageStatus = ClusterCoverageStatus.OPEN
    linked_draft_id: str | None = None
    created_at: datetime
    updated_at: datetime


class UncoveredClusterListResponse(BaseModel):
    items: list[UncoveredClusterRead]
    total: int


class UncoveredClusterRecord(UncoveredClusterRead):
    pass


def build_uncovered_cluster_record(
    hotel_code: str,
    *,
    task_id: str,
    cluster_key: str,
    cluster_type: str,
    suggested_question: str,
    suggested_answer: str,
    ask_count: int,
    sample_questions: list[str],
    session_ids: list[str],
    source_reasons: list[str],
    coverage_status: ClusterCoverageStatus = ClusterCoverageStatus.OPEN,
    linked_draft_id: str | None = None,
) -> UncoveredClusterRecord:
    now = datetime.now(UTC)
    return UncoveredClusterRecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        task_id=task_id,
        cluster_key=cluster_key,
        cluster_type=cluster_type,
        suggested_question=suggested_question,
        suggested_answer=suggested_answer,
        ask_count=ask_count,
        sample_questions=sample_questions,
        session_ids=session_ids,
        source_reasons=source_reasons,
        coverage_status=coverage_status,
        linked_draft_id=linked_draft_id,
        created_at=now,
        updated_at=now,
    )


class ClusterConvertToDraftResponse(BaseModel):
    cluster: UncoveredClusterRead
    draft: DraftRead
