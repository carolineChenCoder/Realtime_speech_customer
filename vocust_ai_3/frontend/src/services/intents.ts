import { httpClient } from "./http";
import type { IntentListResponse, IntentPayload, IntentRecord } from "../types/intent";

export async function fetchIntents() {
  const response = await httpClient.get<IntentListResponse>("/intents");
  return response.data;
}

export async function createIntent(payload: IntentPayload) {
  const response = await httpClient.post<IntentRecord>("/intents", payload);
  return response.data;
}

export async function deleteIntent(intentId: string) {
  await httpClient.delete(`/intents/${intentId}`);
}

