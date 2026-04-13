export type ConversationStatus =
  | "active"
  | "completed"
  | "fallback"
  | "cancelled"
  | "closed";

export type ConversationSource =
  | "qa_pair"
  | "document_draft"
  | "rag"
  | "service_fsm"
  | "transfer_rule"
  | "chitchat"
  | "fallback";

export type ConversationIntentType =
  | "consultation"
  | "transfer"
  | "service"
  | "manual_handoff"
  | "chitchat"
  | "fallback";

export type ServiceDialogueState =
  | "idle"
  | "intent_identifying"
  | "slot_filling"
  | "clarifying"
  | "confirming"
  | "completed"
  | "fallback";

export type BotQuestionType =
  | "none"
  | "slot_follow_up"
  | "slot_clarify"
  | "confirmation"
  | "more_help"
  | "post_completion_clarify";

export interface SimulatedActionRecord {
  action_type: string;
  status: string;
  payload: Record<string, unknown>;
}

export interface QueuedIntentRecord {
  intent_id: string;
  intent_code: string;
  intent_name: string;
  slot_values: Record<string, unknown>;
  missing_slots: string[];
}

export interface KnowledgeEvidenceRecord {
  source: ConversationSource;
  title: string | null;
  content: string;
  score: number | null;
  knowledge_id: string | null;
  knowledge_name: string | null;
  retrieval_mode?: string | null;
  embedding_provider?: string | null;
  embedding_model?: string | null;
  embedding_dimension?: number | null;
}

export interface ConversationDebugInfo {
  matched_intent: string;
  matched_intent_type: ConversationIntentType;
  source: ConversationSource;
  matched_question: string | null;
  knowledge_id: string | null;
  knowledge_name: string | null;
  confidence: number;
  reply_strategy: string;
  fallback_reason: string | null;
  llm_provider: string | null;
  llm_model: string | null;
  llm_error: string | null;
  slot_prompt_source?: string | null;
  slot_prompt_slot_key?: string | null;
  slot_prompt_type?: string | null;
  service_state: ServiceDialogueState | null;
  current_service_intent_id: string | null;
  current_service_intent_name: string | null;
  collected_slots: Record<string, unknown>;
  missing_slots: string[];
  queued_intents: QueuedIntentRecord[];
  clarification_reason: string | null;
  service_periodic_summary_text?: string | null;
  service_periodic_summary_turn?: number | null;
  simulated_action: SimulatedActionRecord | null;
  knowledge_evidences: KnowledgeEvidenceRecord[];
}

export interface ConversationTurnRecord {
  id: string;
  session_id: string;
  user_message: string;
  assistant_message: string;
  matched_intent: string;
  matched_intent_type: ConversationIntentType;
  source: ConversationSource;
  knowledge_id: string | null;
  knowledge_name: string | null;
  confidence: number;
  service_state: ServiceDialogueState | null;
  slot_values: Record<string, unknown>;
  missing_slots: string[];
  clarification_reason: string | null;
  simulated_action: SimulatedActionRecord | null;
  reply_strategy?: string | null;
  fallback_reason?: string | null;
  llm_provider?: string | null;
  llm_model?: string | null;
  llm_error?: string | null;
  slot_prompt_source?: string | null;
  slot_prompt_slot_key?: string | null;
  slot_prompt_type?: string | null;
  knowledge_evidences?: KnowledgeEvidenceRecord[];
  created_at: string;
}

export interface ConversationSessionRecord {
  id: string;
  hotel_code: string;
  status: ConversationStatus;
  current_intent: string;
  current_intent_type: ConversationIntentType;
  dialogue_state: ServiceDialogueState;
  last_source: ConversationSource;
  current_service_intent_id: string | null;
  current_service_intent_name: string | null;
  slot_values: Record<string, unknown>;
  missing_slots: string[];
  queued_intents: QueuedIntentRecord[];
  last_bot_question_type: BotQuestionType;
  clarification_reason: string | null;
  last_simulated_action: SimulatedActionRecord | null;
  last_user_message: string | null;
  last_assistant_message: string | null;
  turn_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  items: ConversationSessionRecord[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
  has_more: boolean;
}

export interface ConversationDetailRecord extends ConversationSessionRecord {
  turns: ConversationTurnRecord[];
}

export interface TestMessagePayload {
  session_id?: string | null;
  user_message: string;
}

export interface TestMessageResponse {
  session: ConversationSessionRecord;
  turn: ConversationTurnRecord;
  assistant_message: string;
  debug: ConversationDebugInfo;
}
