from datetime import datetime, timedelta, timezone
UTC = timezone.utc

from uuid import UUID

import jwt
from fastapi import HTTPException, status
from jwt import InvalidTokenError

from app.core.config import settings
from app.modules.auth.constants import ROLE_PERMISSIONS, SystemRole
from app.schemas.auth import AuthUser, LoginRequest, LoginResponse, SessionPayload
from app.schemas.hotel import HotelSummary

DEMO_USER_ID = UUID("00000000-0000-0000-0000-000000000001")
ACCESS_TOKEN_EXPIRE_HOURS = 12


def build_permissions(roles: list[str]) -> list[str]:
    permissions: set[str] = set()

    for role in roles:
        try:
            permissions.update(ROLE_PERMISSIONS[SystemRole(role)])
        except ValueError:
            continue

    return sorted(permissions)


def get_demo_hotels() -> list[HotelSummary]:
    return [
        HotelSummary(code="demo-hotel", name="演示酒店", timezone="Asia/Shanghai"),
        HotelSummary(code="hotel-a", name="酒店 A", timezone="Asia/Shanghai"),
        HotelSummary(code="hotel-b", name="酒店 B", timezone="Asia/Shanghai"),
    ]


def get_default_hotel(hotels: list[HotelSummary]) -> HotelSummary:
    for hotel in hotels:
        if hotel.code == settings.default_hotel_code:
            return hotel

    return hotels[0]


def authenticate_user(payload: LoginRequest) -> AuthUser:
    if payload.email != settings.dev_auth_email or payload.password != settings.dev_auth_password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    roles = [SystemRole.SUPER_ADMIN.value, SystemRole.HOTEL_ADMIN.value]

    return AuthUser(
        id=str(DEMO_USER_ID),
        email=settings.dev_auth_email,
        display_name=settings.dev_auth_display_name,
        roles=roles,
        permissions=build_permissions(roles),
        is_superuser=True,
    )


def build_session_payload(user: AuthUser) -> SessionPayload:
    hotels = get_demo_hotels()
    current_hotel = get_default_hotel(hotels)
    return SessionPayload(user=user, hotels=hotels, current_hotel=current_hotel)


def create_access_token(user: AuthUser) -> str:
    expire_at = datetime.now(UTC) + timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    payload = {
        "sub": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "roles": user.roles,
        "permissions": user.permissions,
        "is_superuser": user.is_superuser,
        "exp": expire_at,
    }

    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def create_login_response(payload: LoginRequest) -> LoginResponse:
    user = authenticate_user(payload)
    session = build_session_payload(user)

    return LoginResponse(
        access_token=create_access_token(user),
        user=session.user,
        hotels=session.hotels,
        current_hotel=session.current_hotel,
    )


def parse_token(token: str) -> AuthUser:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
        ) from exc

    return AuthUser(
        id=payload["sub"],
        email=payload["email"],
        display_name=payload["display_name"],
        roles=payload.get("roles", []),
        permissions=payload.get("permissions", []),
        is_superuser=payload.get("is_superuser", False),
    )
