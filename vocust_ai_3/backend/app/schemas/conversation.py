from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ConversationStatus(StrEnum):
    ACTIVE = "active"
    COMPLETED = "completed"
    FALLBACK = "fallback"
    CANCELLED = "cancelled"
    CLOSED = "closed"


class ConversationSource(StrEnum):
    QA_PAIR = "qa_pair"
    DOCUMENT_DRAFT = "document_draft"
    RAG = "rag"
    SERVICE_FSM = "service_fsm"
    TRANSFER_RULE = "transfer_rule"
    CHITCHAT = "chitchat"
    FALLBACK = "fallback"


class ConversationIntentType(StrEnum):
    CONSULTATION = "consultation"
    TRANSFER = "transfer"
    SERVICE = "service"
    MANUAL_HANDOFF = "manual_handoff"
    CHITCHAT = "chitchat"
    FALLBACK = "fallback"


class ServiceDialogueState(StrEnum):
    IDLE = "idle"
    INTENT_IDENTIFYING = "intent_identifying"
    SLOT_FILLING = "slot_filling"
    CLARIFYING = "clarifying"
    CONFIRMING = "confirming"
    COMPLETED = "completed"
    FALLBACK = "fallback"


class BotQuestionType(StrEnum):
    NONE = "none"
    SLOT_FOLLOW_UP = "slot_follow_up"
    SLOT_CLARIFY = "slot_clarify"
    CONFIRMATION = "confirmation"
    MORE_HELP = "more_help"
    POST_COMPLETION_CLARIFY = "post_completion_clarify"


class SimulatedActionRead(BaseModel):
    action_type: str
    status: str
    payload: dict[str, Any] = Field(default_factory=dict)


class QueuedIntentRead(BaseModel):
    intent_id: str
    intent_code: str
    intent_name: str
    slot_values: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)


class TestMessageRequest(BaseModel):
    session_id: str | None = None
    user_message: str = Field(min_length=1, max_length=1000)
    # Optional intent hint from client-side ASR (e.g. Qwen-Omni on voice
    # pipeline). Used to detect topic switches during slot-filling so the
    # conversation can escape a stuck service FSM when the user clearly
    # pivots to a new question.
    asr_intent: str | None = None


class KnowledgeEvidenceRead(BaseModel):
    source: ConversationSource
    title: str | None = None
    content: str
    score: float | None = Field(default=None, ge=0, le=1)
    knowledge_id: str | None = None
    knowledge_name: str | None = None
    retrieval_mode: str | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = Field(default=None, ge=1)


class PendingActionRead(BaseModel):
    action_type: str
    target_name: str | None = None
    topic: str | None = None
    trigger_hint: str | None = None
    source: ConversationSource = ConversationSource.RAG
    confidence: float = Field(default=0.0, ge=0, le=1)
    awaiting_confirmation: bool = False


class ConversationDebugInfo(BaseModel):
    matched_intent: str
    matched_intent_type: ConversationIntentType
    source: ConversationSource
    matched_question: str | None = None
    knowledge_id: str | None = None
    knowledge_name: str | None = None
    confidence: float = Field(ge=0, le=1)
    reply_strategy: str
    fallback_reason: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_error: str | None = None
    service_state: ServiceDialogueState | None = None
    current_service_intent_id: str | None = None
    current_service_intent_name: str | None = None
    collected_slots: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    queued_intents: list[QueuedIntentRead] = Field(default_factory=list)
    clarification_reason: str | None = None
    service_periodic_summary_text: str | None = None
    service_periodic_summary_turn: int | None = None
    slot_prompt_source: str | None = None
    slot_prompt_slot_key: str | None = None
    slot_prompt_type: str | None = None
    simulated_action: SimulatedActionRead | None = None
    knowledge_evidences: list[KnowledgeEvidenceRead] = Field(default_factory=list)
    call_ended: bool = False


class ConversationTurnRead(BaseModel):
    id: str
    session_id: str
    user_message: str
    assistant_message: str
    matched_intent: str
    matched_intent_type: ConversationIntentType
    source: ConversationSource
    knowledge_id: str | None = None
    knowledge_name: str | None = None
    confidence: float = Field(ge=0, le=1)
    service_state: ServiceDialogueState | None = None
    slot_values: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    clarification_reason: str | None = None
    simulated_action: SimulatedActionRead | None = None
    reply_strategy: str | None = None
    fallback_reason: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_error: str | None = None
    slot_prompt_source: str | None = None
    slot_prompt_slot_key: str | None = None
    slot_prompt_type: str | None = None
    knowledge_evidences: list[KnowledgeEvidenceRead] = Field(default_factory=list)
    created_at: datetime


class ConversationSessionRead(BaseModel):
    id: str
    hotel_code: str
    status: ConversationStatus
    current_intent: str
    current_intent_type: ConversationIntentType
    dialogue_state: ServiceDialogueState = ServiceDialogueState.IDLE
    last_source: ConversationSource
    current_service_intent_id: str | None = None
    current_service_intent_name: str | None = None
    slot_values: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    queued_intents: list[QueuedIntentRead] = Field(default_factory=list)
    last_bot_question_type: BotQuestionType = BotQuestionType.NONE
    clarification_reason: str | None = None
    last_simulated_action: SimulatedActionRead | None = None
    semantic_memory_summary: str | None = None
    pending_action: PendingActionRead | None = None
    service_confirmed_slot_values: dict[str, Any] = Field(default_factory=dict)
    service_periodic_summary_slot_values: dict[str, Any] = Field(default_factory=dict)
    service_periodic_summary_text: str | None = None
    service_periodic_summary_turn: int = 0
    last_user_message: str | None = None
    last_assistant_message: str | None = None
    turn_count: int = 0
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    items: list[ConversationSessionRead]
    total: int
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total_pages: int = Field(ge=0)
    has_more: bool


class ConversationDetailRead(ConversationSessionRead):
    turns: list[ConversationTurnRead]


class TestMessageResponse(BaseModel):
    session: ConversationSessionRead
    turn: ConversationTurnRead
    assistant_message: str
    debug: ConversationDebugInfo


class ConversationTurnRecord(ConversationTurnRead):
    pass


class ConversationSessionRecord(ConversationSessionRead):
    pass


def build_conversation_session_record(hotel_code: str) -> ConversationSessionRecord:
    now = datetime.now(UTC)
    return ConversationSessionRecord(
        id=str(uuid4()),
        hotel_code=hotel_code,
        status=ConversationStatus.ACTIVE,
        current_intent="fallback",
        current_intent_type=ConversationIntentType.FALLBACK,
        dialogue_state=ServiceDialogueState.IDLE,
        last_source=ConversationSource.FALLBACK,
        current_service_intent_id=None,
        current_service_intent_name=None,
        slot_values={},
        missing_slots=[],
        queued_intents=[],
        last_bot_question_type=BotQuestionType.NONE,
        clarification_reason=None,
        last_simulated_action=None,
        semantic_memory_summary=None,
        pending_action=None,
        service_confirmed_slot_values={},
        service_periodic_summary_slot_values={},
        service_periodic_summary_text=None,
        service_periodic_summary_turn=0,
        last_user_message=None,
        last_assistant_message=None,
        turn_count=0,
        created_at=now,
        updated_at=now,
    )


def build_conversation_turn_record(
    *,
    session_id: str,
    user_message: str,
    assistant_message: str,
    matched_intent: str,
    matched_intent_type: ConversationIntentType,
    source: ConversationSource,
    knowledge_id: str | None,
    knowledge_name: str | None,
    confidence: float,
    service_state: ServiceDialogueState | None = None,
    slot_values: dict[str, Any] | None = None,
    missing_slots: list[str] | None = None,
    clarification_reason: str | None = None,
    simulated_action: SimulatedActionRead | None = None,
    reply_strategy: str | None = None,
    fallback_reason: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_error: str | None = None,
    slot_prompt_source: str | None = None,
    slot_prompt_slot_key: str | None = None,
    slot_prompt_type: str | None = None,
    knowledge_evidences: list[KnowledgeEvidenceRead] | None = None,
) -> ConversationTurnRecord:
    return ConversationTurnRecord(
        id=str(uuid4()),
        session_id=session_id,
        user_message=user_message,
        assistant_message=assistant_message,
        matched_intent=matched_intent,
        matched_intent_type=matched_intent_type,
        source=source,
        knowledge_id=knowledge_id,
        knowledge_name=knowledge_name,
        confidence=confidence,
        service_state=service_state,
        slot_values=slot_values or {},
        missing_slots=missing_slots or [],
        clarification_reason=clarification_reason,
        simulated_action=simulated_action,
        reply_strategy=reply_strategy,
        fallback_reason=fallback_reason,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_error=llm_error,
        slot_prompt_source=slot_prompt_source,
        slot_prompt_slot_key=slot_prompt_slot_key,
        slot_prompt_type=slot_prompt_type,
        knowledge_evidences=knowledge_evidences or [],
        created_at=datetime.now(UTC),
    )
