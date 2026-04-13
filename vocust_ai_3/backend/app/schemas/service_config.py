from datetime import datetime
from enum import StrEnum
import re
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from app.schemas.knowledge import ActionType, ValidityType


class SlotType(StrEnum):
    TEXT = "text"
    NUMBER = "number"
    SINGLE_SELECT = "single_select"
    MULTI_SELECT = "multi_select"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    LOCATION_TEXT = "location_text"


class ItemGuideTriggerMode(StrEnum):
    MISSING_QUANTITY = "missing_quantity"
    FIRST_HIT_ALWAYS = "first_hit_always"


class ServiceExecutionMode(StrEnum):
    COLLECT_AND_EXECUTE = "collect_and_execute"
    MANUAL_TRANSFER = "manual_transfer"


class ServiceExecutionWindow(BaseModel):
    rule_name: str | None = Field(default=None, max_length=64)
    mode: ServiceExecutionMode = ServiceExecutionMode.COLLECT_AND_EXECUTE
    weekdays: list[int] = Field(default_factory=list)
    start_time: str | None = None
    end_time: str | None = None
    priority: int = 100
    is_enabled: bool = True

    @field_validator("weekdays")
    @classmethod
    def validate_weekdays(cls, value: list[int]) -> list[int]:
        normalized: list[int] = []
        seen: set[int] = set()

        for day in value:
            if day < 1 or day > 7:
                raise ValueError("weekday must be between 1 and 7.")
            if day in seen:
                continue
            seen.add(day)
            normalized.append(day)

        return normalized

    @field_validator("start_time", "end_time")
    @classmethod
    def validate_time_text(cls, value: str | None) -> str | None:
        if value is None:
            return None

        normalized = value.strip()
        if not normalized:
            return None

        if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", normalized) is None:
            raise ValueError("time must match HH:MM (24-hour format).")

        return normalized


class ServiceIntentBase(BaseModel):
    intent_code: str = Field(min_length=1, max_length=64)
    intent_name: str = Field(min_length=1, max_length=128)
    description: str | None = None
    example_utterances: list[str] = Field(default_factory=list)
    priority: int = 100
    confirmation_template: str = Field(min_length=1)
    completion_template: str = Field(min_length=1)
    more_help_template: str = Field(min_length=1)
    cancel_template: str = Field(min_length=1)
    action_type: ActionType = ActionType.BROADCAST
    manual_transfer_round: int | None = None
    transfer_target_name: str | None = None
    transfer_target_number: str | None = None
    work_order_type_id: str | None = None
    validity_type: ValidityType = ValidityType.PERMANENT
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    execution_windows: list[ServiceExecutionWindow] = Field(default_factory=list)
    is_enabled: bool = True


class ServiceIntentCreate(ServiceIntentBase):
    pass


class ServiceIntentUpdate(ServiceIntentBase):
    pass


class ServiceIntentRead(ServiceIntentBase):
    id: str
    hotel_code: str


class ServiceIntentListResponse(BaseModel):
    items: list[ServiceIntentRead]
    total: int


class ServiceIntentRecord(ServiceIntentRead):
    pass


def build_service_intent_record(hotel_code: str, payload: ServiceIntentBase) -> ServiceIntentRecord:
    return ServiceIntentRecord(id=str(uuid4()), hotel_code=hotel_code, **payload.model_dump())


class SlotDefinitionBase(BaseModel):
    slot_key: str = Field(min_length=1, max_length=64)
    slot_name: str = Field(min_length=1, max_length=128)
    slot_type: SlotType
    is_multi_value: bool = False
    default_value: str | None = None
    enum_options: list[str] = Field(default_factory=list)
    allow_llm_guess: bool = True
    validation_rules: list[str] = Field(default_factory=list)
    follow_up_prompt: str = Field(min_length=1)
    clarify_prompt: str = Field(min_length=1)
    confirm_label: str = Field(min_length=1, max_length=64)
    is_enabled: bool = True


class SlotDefinitionCreate(SlotDefinitionBase):
    pass


class SlotDefinitionUpdate(SlotDefinitionBase):
    pass


class SlotDefinitionRead(SlotDefinitionBase):
    id: str
    hotel_code: str


class SlotDefinitionListResponse(BaseModel):
    items: list[SlotDefinitionRead]
    total: int


class SlotDefinitionRecord(SlotDefinitionRead):
    pass


def build_slot_definition_record(hotel_code: str, payload: SlotDefinitionBase) -> SlotDefinitionRecord:
    return SlotDefinitionRecord(id=str(uuid4()), hotel_code=hotel_code, **payload.model_dump())


class IntentSlotBindingBase(BaseModel):
    service_intent_id: str = Field(min_length=1)
    slot_id: str = Field(min_length=1)
    display_order: int = 1
    is_required: bool = True
    override_default_value: str | None = None
    override_follow_up_prompt: str | None = None
    override_clarify_prompt: str | None = None
    override_validation_rules: list[str] = Field(default_factory=list)
    is_enabled: bool = True


class IntentSlotBindingCreate(IntentSlotBindingBase):
    pass


class IntentSlotBindingUpdate(IntentSlotBindingBase):
    pass


class IntentSlotBindingRead(IntentSlotBindingBase):
    id: str
    hotel_code: str


class IntentSlotBindingListResponse(BaseModel):
    items: list[IntentSlotBindingRead]
    total: int


class IntentSlotBindingRecord(IntentSlotBindingRead):
    pass


def build_intent_slot_binding_record(
    hotel_code: str, payload: IntentSlotBindingBase
) -> IntentSlotBindingRecord:
    return IntentSlotBindingRecord(id=str(uuid4()), hotel_code=hotel_code, **payload.model_dump())


class ItemCatalogBase(BaseModel):
    item_name: str = Field(min_length=1, max_length=128)
    aliases: list[str] = Field(default_factory=list)
    guide_script: str | None = None
    guide_trigger_mode: ItemGuideTriggerMode = ItemGuideTriggerMode.FIRST_HIT_ALWAYS
    option_values: list[str] = Field(default_factory=list)
    option_prompt: str | None = None
    default_quantity: int = Field(ge=1, default=1)
    max_quantity: int = Field(ge=1, default=3)
    over_limit_script: str = Field(min_length=1)
    out_of_stock_script: str = Field(min_length=1)
    is_enabled: bool = True


class ItemCatalogCreate(ItemCatalogBase):
    pass


class ItemCatalogUpdate(ItemCatalogBase):
    pass


class ItemCatalogRead(ItemCatalogBase):
    id: str
    hotel_code: str


class ItemCatalogListResponse(BaseModel):
    items: list[ItemCatalogRead]
    total: int


class ItemCatalogRecord(ItemCatalogRead):
    pass


def build_item_catalog_record(hotel_code: str, payload: ItemCatalogBase) -> ItemCatalogRecord:
    return ItemCatalogRecord(id=str(uuid4()), hotel_code=hotel_code, **payload.model_dump())


class ItemCatalogTemplateItem(ItemCatalogBase):
    pass


class ItemCatalogTemplateRead(BaseModel):
    template_code: str
    template_name: str
    source_file: str | None = None
    items: list[ItemCatalogTemplateItem] = Field(default_factory=list)
    total: int = 0


class ItemCatalogTemplateApplyResponse(BaseModel):
    template_code: str
    applied_count: int
    created_count: int
    updated_count: int


class ItemCatalogImportError(BaseModel):
    row_number: int
    message: str


class ItemCatalogImportResponse(BaseModel):
    total_rows: int
    success_count: int
    failure_count: int
    imported_items: list[ItemCatalogRead] = Field(default_factory=list)
    errors: list[ItemCatalogImportError] = Field(default_factory=list)


class RetrievalStrategyConfigBase(BaseModel):
    focus_guard_enabled: bool = True
    existence_consistency_guard_enabled: bool = True
    object_alias_groups: dict[str, list[str]] = Field(default_factory=dict)
    object_group_labels: dict[str, str] = Field(default_factory=dict)
    object_query_expansion_templates: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    existence_query_markers: list[str] = Field(default_factory=list)
    existence_negative_prefixes: list[str] = Field(default_factory=list)
    existence_positive_prefixes: list[str] = Field(default_factory=list)
    existence_positive_hints: list[str] = Field(default_factory=list)
    service_slot_follow_up_templates: dict[str, list[str]] = Field(default_factory=dict)
    service_slot_clarify_templates: dict[str, list[str]] = Field(default_factory=dict)


class RetrievalStrategyConfigUpdate(RetrievalStrategyConfigBase):
    pass


class RetrievalStrategyConfigRead(RetrievalStrategyConfigBase):
    hotel_code: str


class IndustryPresetSlotRead(BaseModel):
    slot_key: str
    slot_name: str
    slot_type: SlotType
    is_required_default: bool
    description: str | None = None


class IndustryPresetIntentRead(BaseModel):
    intent_code: str
    intent_name: str
    description: str | None = None
    slots: list[IndustryPresetSlotRead] = Field(default_factory=list)


class IndustryPresetRead(BaseModel):
    industry_code: str
    industry_name: str
    intents: list[IndustryPresetIntentRead] = Field(default_factory=list)


class IndustryPresetApplySlotSelection(BaseModel):
    slot_key: str = Field(min_length=1, max_length=64)
    enabled: bool = True
    is_required: bool | None = None


class IndustryPresetApplyIntentSelection(BaseModel):
    intent_code: str = Field(min_length=1, max_length=64)
    enabled: bool = True
    slot_selections: list[IndustryPresetApplySlotSelection] = Field(default_factory=list)


class IndustryPresetApplyRequest(BaseModel):
    intents: list[IndustryPresetApplyIntentSelection] = Field(default_factory=list)


class IndustryPresetApplyResponse(BaseModel):
    industry_code: str
    applied_intent_count: int
    created_intent_count: int
    updated_intent_count: int
    created_slot_count: int
    updated_slot_count: int
    created_binding_count: int
    updated_binding_count: int
