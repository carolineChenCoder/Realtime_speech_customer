import { httpClient } from "./http";
import type {
  IndustryPresetApplyPayload,
  IndustryPresetApplyResponse,
  IndustryPresetRecord,
  IntentSlotBindingListResponse,
  IntentSlotBindingPayload,
  IntentSlotBindingRecord,
  ItemCatalogListResponse,
  ItemCatalogImportResponse,
  ItemCatalogPayload,
  ItemCatalogRecord,
  ItemCatalogTemplateApplyResponse,
  ItemCatalogTemplateRecord,
  RetrievalStrategyConfigPayload,
  RetrievalStrategyConfigRecord,
  ServiceIntentListResponse,
  ServiceIntentPayload,
  ServiceIntentRecord,
  SlotDefinitionListResponse,
  SlotDefinitionPayload,
  SlotDefinitionRecord,
} from "../types/serviceConfig";

export async function fetchServiceIntents() {
  const response = await httpClient.get<ServiceIntentListResponse>("/service-config/intents");
  return response.data;
}

export async function createServiceIntent(payload: ServiceIntentPayload) {
  const response = await httpClient.post<ServiceIntentRecord>("/service-config/intents", payload);
  return response.data;
}

export async function updateServiceIntent(serviceIntentId: string, payload: ServiceIntentPayload) {
  const response = await httpClient.put<ServiceIntentRecord>(
    `/service-config/intents/${serviceIntentId}`,
    payload
  );
  return response.data;
}

export async function deleteServiceIntent(serviceIntentId: string) {
  await httpClient.delete(`/service-config/intents/${serviceIntentId}`);
}

export async function fetchSlotDefinitions() {
  const response = await httpClient.get<SlotDefinitionListResponse>("/service-config/slots");
  return response.data;
}

export async function createSlotDefinition(payload: SlotDefinitionPayload) {
  const response = await httpClient.post<SlotDefinitionRecord>("/service-config/slots", payload);
  return response.data;
}

export async function updateSlotDefinition(slotId: string, payload: SlotDefinitionPayload) {
  const response = await httpClient.put<SlotDefinitionRecord>(`/service-config/slots/${slotId}`, payload);
  return response.data;
}

export async function deleteSlotDefinition(slotId: string) {
  await httpClient.delete(`/service-config/slots/${slotId}`);
}

export async function fetchIntentSlotBindings(serviceIntentId?: string) {
  const response = await httpClient.get<IntentSlotBindingListResponse>("/service-config/bindings", {
    params: serviceIntentId ? { service_intent_id: serviceIntentId } : undefined,
  });
  return response.data;
}

export async function createIntentSlotBinding(payload: IntentSlotBindingPayload) {
  const response = await httpClient.post<IntentSlotBindingRecord>("/service-config/bindings", payload);
  return response.data;
}

export async function updateIntentSlotBinding(bindingId: string, payload: IntentSlotBindingPayload) {
  const response = await httpClient.put<IntentSlotBindingRecord>(
    `/service-config/bindings/${bindingId}`,
    payload
  );
  return response.data;
}

export async function deleteIntentSlotBinding(bindingId: string) {
  await httpClient.delete(`/service-config/bindings/${bindingId}`);
}

export async function fetchItemCatalog() {
  const response = await httpClient.get<ItemCatalogListResponse>("/service-config/items");
  return response.data;
}

export async function fetchItemCatalogTemplate(templateCode: string) {
  const response = await httpClient.get<ItemCatalogTemplateRecord>(
    `/service-config/item-templates/${templateCode}`
  );
  return response.data;
}

export async function applyItemCatalogTemplate(templateCode: string) {
  const response = await httpClient.post<ItemCatalogTemplateApplyResponse>(
    `/service-config/item-templates/${templateCode}/apply`
  );
  return response.data;
}

export async function importItemCatalog(file: File) {
  const formData = new FormData();
  formData.append("file", file);
  const response = await httpClient.post<ItemCatalogImportResponse>("/service-config/items/import", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  return response.data;
}

export async function createItemCatalogItem(payload: ItemCatalogPayload) {
  const response = await httpClient.post<ItemCatalogRecord>("/service-config/items", payload);
  return response.data;
}

export async function updateItemCatalogItem(itemId: string, payload: ItemCatalogPayload) {
  const response = await httpClient.put<ItemCatalogRecord>(`/service-config/items/${itemId}`, payload);
  return response.data;
}

export async function deleteItemCatalogItem(itemId: string) {
  await httpClient.delete(`/service-config/items/${itemId}`);
}

export async function fetchRetrievalStrategyConfig() {
  const response = await httpClient.get<RetrievalStrategyConfigRecord>("/service-config/retrieval-strategy");
  return response.data;
}

export async function updateRetrievalStrategyConfig(payload: RetrievalStrategyConfigPayload) {
  const response = await httpClient.put<RetrievalStrategyConfigRecord>(
    "/service-config/retrieval-strategy",
    payload
  );
  return response.data;
}

export async function fetchIndustryPreset(industryCode: string) {
  const response = await httpClient.get<IndustryPresetRecord>(
    `/service-config/industry-presets/${industryCode}`
  );
  return response.data;
}

export async function applyIndustryPreset(industryCode: string, payload: IndustryPresetApplyPayload) {
  const response = await httpClient.post<IndustryPresetApplyResponse>(
    `/service-config/industry-presets/${industryCode}/apply`,
    payload
  );
  return response.data;
}
