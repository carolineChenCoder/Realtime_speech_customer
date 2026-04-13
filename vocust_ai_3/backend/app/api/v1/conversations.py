from fastapi import APIRouter, Depends, Query

from app.api.context import get_hotel_code
from app.api.deps import get_current_user
from app.modules.conversation.service import get_conversation_detail, list_conversations, run_test_message
from app.schemas.auth import AuthUser
from app.schemas.conversation import (
    ConversationDetailRead,
    ConversationIntentType,
    ConversationListResponse,
    ConversationSource,
    TestMessageRequest,
    TestMessageResponse,
)

router = APIRouter()


@router.get("", response_model=ConversationListResponse)
async def get_conversation_list(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=5000),
    search: str | None = Query(default=None, max_length=200),
    intent_type: ConversationIntentType | None = Query(default=None),
    source: ConversationSource | None = Query(default=None),
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ConversationListResponse:
    _ = current_user
    return list_conversations(
        hotel_code,
        page=page,
        page_size=page_size,
        search=search,
        intent_type=intent_type,
        source=source,
    )


@router.get("/{session_id}", response_model=ConversationDetailRead)
async def get_conversation_detail_item(
    session_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ConversationDetailRead:
    _ = current_user
    return get_conversation_detail(hotel_code, session_id)


@router.post("/test", response_model=TestMessageResponse)
async def run_test_message_item(
    payload: TestMessageRequest,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> TestMessageResponse:
    _ = current_user
    return run_test_message(hotel_code, payload)
