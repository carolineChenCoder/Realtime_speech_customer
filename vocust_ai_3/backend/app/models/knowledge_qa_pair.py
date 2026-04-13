from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import DateTime, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, SoftDeleteMixin, TimestampMixin


class KnowledgeQAPair(TimestampMixin, SoftDeleteMixin, Base):
    __tablename__ = "knowledge_qa_pairs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    hotel_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    hotel_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="manual")
    question: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    similar_questions: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    standard_answer: Mapped[str] = mapped_column(Text, nullable=False)
    qa_category: Mapped[str] = mapped_column(String(32), nullable=False, default="consultation")
    answer_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="rewrite_by_llm")
    action_type: Mapped[str] = mapped_column(String(32), nullable=False, default="broadcast")
    manual_transfer_round: Mapped[int | None] = mapped_column(Integer, nullable=True)
    transfer_target_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    transfer_target_number: Mapped[str | None] = mapped_column(String(64), nullable=True)
    work_order_type_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    validity_type: Mapped[str] = mapped_column(String(32), nullable=False, default="permanent")
    valid_from: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    valid_to: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    tags: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="draft")
