from enum import StrEnum
from uuid import uuid4

from pydantic import BaseModel, Field


class IntentType(StrEnum):
    CONSULTATION = "consultation"
    SERVICE = "service"
    TRANSFER = "transfer"
    MANUAL = "manual"
    FALLBACK = "fallback"
    CUSTOM = "custom"


class IntentBase(BaseModel):
    intent_name: str = Field(min_length=1, max_length=128)
    intent_type: IntentType
    description: str | None = None
    example_utterances: list[str] = Field(default_factory=list)
    priority: int = 100
    confidence_threshold: int = 70
    handler_type: str = "consultation"
    is_enabled: bool = True


class IntentCreate(IntentBase):
    pass


class IntentUpdate(IntentBase):
    pass


class IntentRead(IntentBase):
    id: str
    hotel_code: str


class IntentListResponse(BaseModel):
    items: list[IntentRead]
    total: int


class IntentRecord(IntentRead):
    pass


def build_intent_record(hotel_code: str, payload: IntentBase) -> IntentRecord:
    return IntentRecord(id=str(uuid4()), hotel_code=hotel_code, **payload.model_dump())

