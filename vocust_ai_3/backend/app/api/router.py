from fastapi import APIRouter

from app.api.v1.auth import router as auth_router
from app.api.v1.conversations import router as conversation_router
from app.api.v1.health import router as health_router
from app.api.v1.hotels import router as hotel_router
from app.api.v1.intents import router as intent_router
from app.api.v1.knowledge import router as knowledge_router
from app.api.v1.prelaunch_validation import router as prelaunch_validation_router
from app.api.v1.quality import router as quality_router
from app.api.v1.service_config import router as service_config_router
from app.api.v1.voice_ws import router as voice_ws_router

api_router = APIRouter()
api_router.include_router(auth_router, prefix="/auth", tags=["auth"])
api_router.include_router(health_router, prefix="/health", tags=["health"])
api_router.include_router(hotel_router, prefix="/hotels", tags=["hotels"])
api_router.include_router(intent_router, prefix="/intents", tags=["intents"])
api_router.include_router(knowledge_router, prefix="/knowledge", tags=["knowledge"])
api_router.include_router(conversation_router, prefix="/conversations", tags=["conversations"])
api_router.include_router(service_config_router, prefix="/service-config", tags=["service-config"])
api_router.include_router(quality_router, prefix="/quality", tags=["quality"])
api_router.include_router(
    prelaunch_validation_router,
    prefix="/prelaunch-validation",
    tags=["prelaunch-validation"],
)
api_router.include_router(voice_ws_router, tags=["voice"])
