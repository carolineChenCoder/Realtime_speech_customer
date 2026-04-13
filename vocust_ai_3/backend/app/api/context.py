from typing import Annotated

from fastapi import Header

from app.core.config import settings


def get_hotel_code(x_hotel_code: Annotated[str | None, Header()] = None) -> str:
    return x_hotel_code or settings.default_hotel_code

