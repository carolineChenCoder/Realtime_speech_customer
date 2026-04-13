from pydantic import BaseModel


class HotelSummary(BaseModel):
    code: str
    name: str
    timezone: str
    default_language: str = "zh-CN"

