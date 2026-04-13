from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from app.api.context import get_hotel_code
from app.api.deps import get_current_user
from app.modules.service_config.service import (
    apply_industry_preset,
    create_intent_slot_binding,
    create_item_catalog_item,
    apply_item_catalog_template,
    create_service_intent,
    create_slot_definition,
    delete_intent_slot_binding,
    delete_item_catalog_item,
    delete_service_intent,
    delete_slot_definition,
    get_intent_slot_binding,
    get_industry_preset,
    get_item_catalog_item,
    get_item_catalog_template,
    get_service_intent,
    get_slot_definition,
    import_item_catalog_from_excel,
    list_intent_slot_bindings,
    list_item_catalog,
    list_service_intents,
    list_slot_definitions,
    get_retrieval_strategy_config,
    update_intent_slot_binding,
    update_item_catalog_item,
    update_retrieval_strategy_config,
    update_service_intent,
    update_slot_definition,
)
from app.schemas.auth import AuthUser
from app.schemas.service_config import (
    IndustryPresetApplyRequest,
    IndustryPresetApplyResponse,
    IndustryPresetRead,
    IntentSlotBindingCreate,
    IntentSlotBindingListResponse,
    IntentSlotBindingRead,
    IntentSlotBindingUpdate,
    ItemCatalogCreate,
    ItemCatalogImportResponse,
    ItemCatalogListResponse,
    ItemCatalogRead,
    ItemCatalogTemplateApplyResponse,
    ItemCatalogTemplateRead,
    ItemCatalogUpdate,
    ServiceIntentCreate,
    ServiceIntentListResponse,
    ServiceIntentRead,
    ServiceIntentUpdate,
    SlotDefinitionCreate,
    SlotDefinitionListResponse,
    SlotDefinitionRead,
    SlotDefinitionUpdate,
    RetrievalStrategyConfigRead,
    RetrievalStrategyConfigUpdate,
)

router = APIRouter()


@router.get("/intents", response_model=ServiceIntentListResponse)
async def get_service_intent_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ServiceIntentListResponse:
    _ = current_user
    return list_service_intents(hotel_code)


@router.post("/intents", response_model=ServiceIntentRead, status_code=status.HTTP_201_CREATED)
async def create_service_intent_item(
    payload: ServiceIntentCreate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ServiceIntentRead:
    _ = current_user
    return create_service_intent(hotel_code, payload)


@router.get("/intents/{service_intent_id}", response_model=ServiceIntentRead)
async def get_service_intent_item(
    service_intent_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ServiceIntentRead:
    _ = current_user
    return get_service_intent(hotel_code, service_intent_id)


@router.put("/intents/{service_intent_id}", response_model=ServiceIntentRead)
async def update_service_intent_item(
    service_intent_id: str,
    payload: ServiceIntentUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ServiceIntentRead:
    _ = current_user
    return update_service_intent(hotel_code, service_intent_id, payload)


@router.delete("/intents/{service_intent_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_service_intent_item(
    service_intent_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_service_intent(hotel_code, service_intent_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/slots", response_model=SlotDefinitionListResponse)
async def get_slot_definition_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> SlotDefinitionListResponse:
    _ = current_user
    return list_slot_definitions(hotel_code)


@router.post("/slots", response_model=SlotDefinitionRead, status_code=status.HTTP_201_CREATED)
async def create_slot_definition_item(
    payload: SlotDefinitionCreate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> SlotDefinitionRead:
    _ = current_user
    return create_slot_definition(hotel_code, payload)


@router.get("/slots/{slot_id}", response_model=SlotDefinitionRead)
async def get_slot_definition_item(
    slot_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> SlotDefinitionRead:
    _ = current_user
    return get_slot_definition(hotel_code, slot_id)


@router.put("/slots/{slot_id}", response_model=SlotDefinitionRead)
async def update_slot_definition_item(
    slot_id: str,
    payload: SlotDefinitionUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> SlotDefinitionRead:
    _ = current_user
    return update_slot_definition(hotel_code, slot_id, payload)


@router.delete("/slots/{slot_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_slot_definition_item(
    slot_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_slot_definition(hotel_code, slot_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/bindings", response_model=IntentSlotBindingListResponse)
async def get_intent_slot_binding_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
    service_intent_id: str | None = Query(default=None),
) -> IntentSlotBindingListResponse:
    _ = current_user
    return list_intent_slot_bindings(hotel_code, service_intent_id=service_intent_id)


@router.post("/bindings", response_model=IntentSlotBindingRead, status_code=status.HTTP_201_CREATED)
async def create_intent_slot_binding_item(
    payload: IntentSlotBindingCreate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IntentSlotBindingRead:
    _ = current_user
    return create_intent_slot_binding(hotel_code, payload)


@router.get("/bindings/{binding_id}", response_model=IntentSlotBindingRead)
async def get_intent_slot_binding_item(
    binding_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IntentSlotBindingRead:
    _ = current_user
    return get_intent_slot_binding(hotel_code, binding_id)


@router.put("/bindings/{binding_id}", response_model=IntentSlotBindingRead)
async def update_intent_slot_binding_item(
    binding_id: str,
    payload: IntentSlotBindingUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IntentSlotBindingRead:
    _ = current_user
    return update_intent_slot_binding(hotel_code, binding_id, payload)


@router.delete("/bindings/{binding_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_intent_slot_binding_item(
    binding_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_intent_slot_binding(hotel_code, binding_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/items", response_model=ItemCatalogListResponse)
async def get_item_catalog_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ItemCatalogListResponse:
    _ = current_user
    return list_item_catalog(hotel_code)


@router.get("/item-templates/{template_code}", response_model=ItemCatalogTemplateRead)
async def get_item_catalog_template_api(
    template_code: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ItemCatalogTemplateRead:
    _ = current_user
    _ = hotel_code
    return get_item_catalog_template(template_code)


@router.post(
    "/item-templates/{template_code}/apply",
    response_model=ItemCatalogTemplateApplyResponse,
)
async def apply_item_catalog_template_api(
    template_code: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ItemCatalogTemplateApplyResponse:
    _ = current_user
    return apply_item_catalog_template(hotel_code, template_code)


@router.post("/items", response_model=ItemCatalogRead, status_code=status.HTTP_201_CREATED)
async def create_item_catalog_item_api(
    payload: ItemCatalogCreate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ItemCatalogRead:
    _ = current_user
    return create_item_catalog_item(hotel_code, payload)


@router.post("/items/import", response_model=ItemCatalogImportResponse)
async def import_item_catalog_items_api(
    file: UploadFile = File(...),
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ItemCatalogImportResponse:
    _ = current_user
    content = await file.read()
    return import_item_catalog_from_excel(hotel_code, file.filename or "item-catalog-import.xlsx", content)


@router.get("/items/{item_id}", response_model=ItemCatalogRead)
async def get_item_catalog_item_api(
    item_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ItemCatalogRead:
    _ = current_user
    return get_item_catalog_item(hotel_code, item_id)


@router.put("/items/{item_id}", response_model=ItemCatalogRead)
async def update_item_catalog_item_api(
    item_id: str,
    payload: ItemCatalogUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ItemCatalogRead:
    _ = current_user
    return update_item_catalog_item(hotel_code, item_id, payload)


@router.delete("/items/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_item_catalog_item_api(
    item_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_item_catalog_item(hotel_code, item_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/retrieval-strategy", response_model=RetrievalStrategyConfigRead)
async def get_retrieval_strategy_config_api(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> RetrievalStrategyConfigRead:
    _ = current_user
    return get_retrieval_strategy_config(hotel_code)


@router.put("/retrieval-strategy", response_model=RetrievalStrategyConfigRead)
async def update_retrieval_strategy_config_api(
    payload: RetrievalStrategyConfigUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> RetrievalStrategyConfigRead:
    _ = current_user
    return update_retrieval_strategy_config(hotel_code, payload)


@router.get("/industry-presets/{industry_code}", response_model=IndustryPresetRead)
async def get_industry_preset_api(
    industry_code: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IndustryPresetRead:
    _ = current_user
    _ = hotel_code
    return get_industry_preset(industry_code)


@router.post(
    "/industry-presets/{industry_code}/apply",
    response_model=IndustryPresetApplyResponse,
)
async def apply_industry_preset_api(
    industry_code: str,
    payload: IndustryPresetApplyRequest,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> IndustryPresetApplyResponse:
    _ = current_user
    return apply_industry_preset(hotel_code, industry_code, payload)
