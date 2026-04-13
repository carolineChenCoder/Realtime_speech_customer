from fastapi import APIRouter, Depends, Response, status

from app.api.context import get_hotel_code
from app.api.deps import get_current_user
from app.modules.intents.service import create_intent, delete_intent, get_intent, list_intents, update_intent
from app.schemas.auth import AuthUser
from app.schemas.intent import IntentCreate, IntentListResponse, IntentRead, IntentUpdate

router = APIRouter()


@router.get("", response_model=IntentListResponse)
async def get_intent_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IntentListResponse:
    _ = current_user
    return list_intents(hotel_code)


@router.post("", response_model=IntentRead, status_code=status.HTTP_201_CREATED)
async def create_intent_item(
    payload: IntentCreate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IntentRead:
    _ = current_user
    return create_intent(hotel_code, payload)


@router.get("/{intent_id}", response_model=IntentRead)
async def get_intent_item(
    intent_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IntentRead:
    _ = current_user
    return get_intent(hotel_code, intent_id)


@router.put("/{intent_id}", response_model=IntentRead)
async def update_intent_item(
    intent_id: str,
    payload: IntentUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IntentRead:
    _ = current_user
    return update_intent(hotel_code, intent_id, payload)


@router.delete("/{intent_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_intent_item(
    intent_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_intent(hotel_code, intent_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)

