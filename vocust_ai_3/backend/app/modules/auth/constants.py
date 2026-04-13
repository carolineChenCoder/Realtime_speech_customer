from enum import StrEnum


class SystemRole(StrEnum):
    SUPER_ADMIN = "super_admin"
    HOTEL_ADMIN = "hotel_admin"
    KNOWLEDGE_OPERATOR = "knowledge_operator"
    QUALITY_OPERATOR = "quality_operator"
    READONLY = "readonly"


ROLE_PERMISSIONS: dict[SystemRole, set[str]] = {
    SystemRole.SUPER_ADMIN: {
        "dashboard:view",
        "knowledge:manage",
        "service_config:manage",
        "conversation:view",
        "quality:manage",
        "hotel:switch",
    },
    SystemRole.HOTEL_ADMIN: {
        "dashboard:view",
        "knowledge:manage",
        "service_config:manage",
        "conversation:view",
        "quality:manage",
        "hotel:switch",
    },
    SystemRole.KNOWLEDGE_OPERATOR: {
        "dashboard:view",
        "knowledge:manage",
        "conversation:view",
    },
    SystemRole.QUALITY_OPERATOR: {
        "dashboard:view",
        "conversation:view",
        "quality:manage",
    },
    SystemRole.READONLY: {
        "dashboard:view",
        "conversation:view",
    },
}
