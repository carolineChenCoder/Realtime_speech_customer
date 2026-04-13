import { httpClient } from "./http";
import type {
  ConversationIntentType,
  ConversationDetailRecord,
  ConversationListResponse,
  ConversationSource,
  TestMessagePayload,
  TestMessageResponse,
} from "../types/conversation";

export interface FetchConversationsParams {
  page?: number;
  page_size?: number;
  search?: string;
  intent_type?: ConversationIntentType;
  source?: ConversationSource;
}

export async function fetchConversations(params?: FetchConversationsParams) {
  const response = await httpClient.get<ConversationListResponse>("/conversations", {
    params,
  });
  return response.data;
}

export async function fetchConversationDetail(sessionId: string) {
  const response = await httpClient.get<ConversationDetailRecord>(`/conversations/${sessionId}`);
  return response.data;
}

export async function sendTestMessage(payload: TestMessagePayload) {
  const response = await httpClient.post<TestMessageResponse>("/conversations/test", payload);
  return response.data;
}
