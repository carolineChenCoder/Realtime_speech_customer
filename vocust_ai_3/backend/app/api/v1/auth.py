from fastapi import APIRouter, Depends

from app.api.deps import get_current_user
from app.modules.auth.service import build_session_payload, create_login_response
from app.schemas.auth import AuthUser, LoginRequest, LoginResponse, SessionPayload

router = APIRouter()


@router.post("/login", response_model=LoginResponse)
async def login(payload: LoginRequest) -> LoginResponse:
    return create_login_response(payload)


@router.get("/me", response_model=SessionPayload)
async def get_me(current_user: AuthUser = Depends(get_current_user)) -> SessionPayload:
    return build_session_payload(current_user)

