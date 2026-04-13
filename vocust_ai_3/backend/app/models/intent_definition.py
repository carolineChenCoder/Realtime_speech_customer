from uuid import UUID, uuid4

from sqlalchemy import Boolean, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, SoftDeleteMixin, TimestampMixin


class IntentDefinition(TimestampMixin, SoftDeleteMixin, Base):
    __tablename__ = "intent_definitions"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    hotel_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    hotel_code: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    intent_name: Mapped[str] = mapped_column(String(128), nullable=False)
    intent_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    example_utterances: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    confidence_threshold: Mapped[int] = mapped_column(Integer, nullable=False, default=70)
    handler_type: Mapped[str] = mapped_column(String(64), nullable=False, default="consultation")
    is_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

