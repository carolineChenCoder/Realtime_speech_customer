from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


class AnswerMode(StrEnum):
    REWRITE_BY_LLM = "rewrite_by_llm"
    FIXED_SCRIPT = "fixed_script"


class ActionType(StrEnum):
    BROADCAST = "broadcast"
    BROADCAST_AND_MANUAL = "broadcast_and_manual"
    BROADCAST_AND_END = "broadcast_and_end"


class QACategory(StrEnum):
    CONSULTATION = "consultation"
    TRANSFER = "transfer"


class ValidityType(StrEnum):
    PERMANENT = "permanent"
    FIXED_TIME = "fixed_time"
    CYCLE_TIME = "cycle_time"


class KnowledgeStatus(StrEnum):
    DRAFT = "draft"
    PUBLISHED = "published"
    INACTIVE = "inactive"


class DocumentParseStatus(StrEnum):
    UPLOADED = "uploaded"
    EXTRACTED = "extracted"
    INDEXED = "indexed"
    FAILED = "failed"


class DraftStatus(StrEnum):
    PENDING_REVIEW = "pending_review"
    PUBLISHED = "published"
    DELETED = "deleted"


class QABase(BaseModel):
    question: str = Field(min_length=1, max_length=255)
    similar_questions: list[str] = Field(default_factory=list)
    standard_answer: str = Field(min_length=1)
    qa_category: QACategory = QACategory.CONSULTATION
    answer_mode: AnswerMode = AnswerMode.REWRITE_BY_LLM
    action_type: ActionType = ActionType.BROADCAST
    manual_transfer_round: int | None = None
    transfer_target_name: str | None = None
    transfer_target_number: str | None = None
    work_order_type_id: str | None = None
    validity_type: ValidityType = ValidityType.PERMANENT
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    tags: list[str] = Field(default_factory=list)


class QACreate(QABase):
    pass


class QAUpdate(QABase):
    pass


class QARead(QABase):
    id: str
    hotel_code: str
    source_type: str
    status: KnowledgeStatus


class QAListResponse(BaseModel):
    items: list[QARead]
    total: int


class QAImportError(BaseModel):
    row_number: int
    field: str | None = None
    message: str
    raw_value: str | None = None


class QAImportResponse(BaseModel):
    total_rows: int
    success_count: int
    failure_count: int
    imported_items: list[QARead] = Field(default_factory=list)
    errors: list[QAImportError] = Field(default_factory=list)


class CollectionImportError(BaseModel):
    sheet_name: str
    row_number: int
    field: str | None = None
    message: str
    raw_value: str | None = None


class CollectionImportResponse(BaseModel):
    total_rows: int
    success_count: int
    failure_count: int
    consultation_success_count: int = 0
    transfer_success_count: int = 0
    service_success_count: int = 0
    item_catalog_success_count: int = 0
    errors: list[CollectionImportError] = Field(default_factory=list)


class QARecord(QARead):
    pass


def build_qa_record(hotel_code: str, payload: QABase) -> QARecord:
    return QARecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        source_type="manual",
        status=KnowledgeStatus.PUBLISHED,
        **payload.model_dump(),
    )


class DocumentRead(BaseModel):
    id: str
    hotel_code: str
    document_name: str
    document_type: str
    source_type: str
    parse_status: DocumentParseStatus
    size_bytes: int
    content_preview: str
    draft_count: int
    chunk_count: int
    created_at: datetime


class DocumentListResponse(BaseModel):
    items: list[DocumentRead]
    total: int


class DocumentContentRead(BaseModel):
    document_id: str
    hotel_code: str
    document_name: str
    content: str
    is_edited: bool = False


class DocumentContentUpdate(BaseModel):
    content: str = Field(min_length=1, max_length=500000)


class DocumentUrlImportPayload(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class DocumentRecord(DocumentRead):
    storage_path: str


class DocumentChunkRead(BaseModel):
    id: str
    hotel_code: str
    document_id: str
    document_name: str
    chunk_index: int
    content: str
    content_preview: str
    token_count: int
    created_at: datetime


class DocumentChunkListResponse(BaseModel):
    items: list[DocumentChunkRead]
    total: int


class DocumentChunkRecord(DocumentChunkRead):
    pass


class DocumentChunkTagRead(BaseModel):
    chunk_id: str
    hotel_code: str
    document_id: str
    document_name: str
    chunk_index: int
    content_preview: str
    auto_tags: list[str] = Field(default_factory=list)
    llm_tags: list[str] = Field(default_factory=list)
    manual_tags: list[str] = Field(default_factory=list)
    effective_tags: list[str] = Field(default_factory=list)


class DocumentChunkTagListResponse(BaseModel):
    items: list[DocumentChunkTagRead]
    total: int


class DocumentChunkTagUpdate(BaseModel):
    tags: list[str] = Field(default_factory=list)


class DocumentChunkTagDeleteSource(StrEnum):
    AUTO = "auto"
    LLM = "llm"
    MANUAL = "manual"
    EFFECTIVE = "effective"


class DocumentChunkTagDelete(BaseModel):
    source: DocumentChunkTagDeleteSource
    tag: str = Field(min_length=1, max_length=64)


class DocumentChunkTagLlmLabelPayload(BaseModel):
    overwrite: bool = True


class DocumentChunkTagLlmLabelResponse(BaseModel):
    document_id: str
    total_chunks: int
    updated_chunks: int
    failed_chunks: int
    items: list[DocumentChunkTagRead] = Field(default_factory=list)


class DraftBase(BaseModel):
    question: str = Field(min_length=1, max_length=255)
    standard_answer: str = Field(min_length=1)
    answer_mode: AnswerMode = AnswerMode.REWRITE_BY_LLM
    action_type: ActionType = ActionType.BROADCAST
    tags: list[str] = Field(default_factory=list)


class DraftUpdate(DraftBase):
    pass


class DraftRead(DraftBase):
    id: str
    hotel_code: str
    source_document_id: str
    source_document_name: str
    status: DraftStatus
    created_at: datetime


class DraftListResponse(BaseModel):
    items: list[DraftRead]
    total: int


class DraftRecord(DraftRead):
    pass


class DraftBatchPublishPayload(BaseModel):
    draft_ids: list[str] = Field(min_length=1)


class DraftBatchPublishFailure(BaseModel):
    draft_id: str
    reason: str


class DraftBatchPublishResponse(BaseModel):
    success_count: int
    failure_count: int
    published_items: list[QARead] = Field(default_factory=list)
    failures: list[DraftBatchPublishFailure] = Field(default_factory=list)


def build_document_record(
    *,
    hotel_code: str,
    document_name: str,
    document_type: str,
    size_bytes: int,
    content_preview: str,
    storage_path: str,
) -> DocumentRecord:
    return DocumentRecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        document_name=document_name,
        document_type=document_type,
        source_type="upload",
        parse_status=DocumentParseStatus.UPLOADED,
        size_bytes=size_bytes,
        content_preview=content_preview,
        draft_count=0,
        chunk_count=0,
        storage_path=storage_path,
        created_at=datetime.now(UTC),
    )


def build_document_chunk_record(
    *,
    hotel_code: str,
    document_id: str,
    document_name: str,
    chunk_index: int,
    content: str,
) -> DocumentChunkRecord:
    preview = content if len(content) <= 120 else f"{content[:117]}..."
    token_count = len(content)
    return DocumentChunkRecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        document_id=document_id,
        document_name=document_name,
        chunk_index=chunk_index,
        content=content,
        content_preview=preview,
        token_count=token_count,
        created_at=datetime.now(UTC),
    )


def build_draft_record(
    *,
    hotel_code: str,
    source_document_id: str,
    source_document_name: str,
    question: str,
    standard_answer: str,
    tags: list[str] | None = None,
) -> DraftRecord:
    return DraftRecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        source_document_id=source_document_id,
        source_document_name=source_document_name,
        question=question,
        standard_answer=standard_answer,
        answer_mode=AnswerMode.REWRITE_BY_LLM,
        action_type=ActionType.BROADCAST,
        tags=tags or [],
        status=DraftStatus.PENDING_REVIEW,
        created_at=datetime.now(UTC),
    )
