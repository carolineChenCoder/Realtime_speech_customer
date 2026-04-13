export type IntentType =
  | "consultation"
  | "service"
  | "transfer"
  | "manual"
  | "fallback"
  | "custom";

export interface IntentRecord {
  id: string;
  hotel_code: string;
  intent_name: string;
  intent_type: IntentType;
  description: string | null;
  example_utterances: string[];
  priority: number;
  confidence_threshold: number;
  handler_type: string;
  is_enabled: boolean;
}

export interface IntentListResponse {
  items: IntentRecord[];
  total: number;
}

export interface IntentPayload {
  intent_name: string;
  intent_type: IntentType;
  description?: string | null;
  example_utterances: string[];
  priority: number;
  confidence_threshold: number;
  handler_type: string;
  is_enabled: boolean;
}

