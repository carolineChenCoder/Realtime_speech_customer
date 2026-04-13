from pydantic import BaseModel, EmailStr

from app.schemas.hotel import HotelSummary


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class AuthUser(BaseModel):
    id: str
    email: EmailStr
    display_name: str
    roles: list[str]
    permissions: list[str]
    is_superuser: bool


class SessionPayload(BaseModel):
    user: AuthUser
    hotels: list[HotelSummary]
    current_hotel: HotelSummary


class LoginResponse(SessionPayload):
    access_token: str
    token_type: str = "bearer"
