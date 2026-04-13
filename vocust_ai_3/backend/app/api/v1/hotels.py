from fastapi import APIRouter, Depends

from app.api.deps import get_current_user
from app.modules.auth.service import build_session_payload
from app.schemas.auth import AuthUser
from app.schemas.hotel import HotelSummary

router = APIRouter()


@router.get("", response_model=list[HotelSummary])
async def list_hotels(current_user: AuthUser = Depends(get_current_user)) -> list[HotelSummary]:
    return build_session_payload(current_user).hotels


@router.get("/current", response_model=HotelSummary)
async def get_current_hotel(current_user: AuthUser = Depends(get_current_user)) -> HotelSummary:
    return build_session_payload(current_user).current_hotel

