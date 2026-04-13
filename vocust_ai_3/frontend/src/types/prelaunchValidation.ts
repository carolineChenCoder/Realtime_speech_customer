import type { ConversationIntentType, ConversationSource } from "./conversation";

export type BatchTestTaskStatus = "running" | "completed" | "failed";

export interface BatchTestParseError {
  row_number: number;
  message: string;
}

export interface BatchTestCaseResult {
  id: string;
  task_id: string;
  row_number: number;
  question: string;
  expected_reply: string | null;
  expected_intent: string | null;
  expected_intent_type: string | null;
  expected_source: string | null;
  expected_slots: Record<string, unknown> | null;
  actual_reply: string | null;
  actual_intent: string | null;
  actual_intent_type: ConversationIntentType | null;
  actual_source: ConversationSource | null;
  actual_slots: Record<string, unknown>;
  actual_missing_slots: string[];
  session_id: string | null;
  turn_count: number;
  auto_completed_turns: number;
  reply_match: boolean | null;
  intent_match: boolean | null;
  intent_type_match: boolean | null;
  source_match: boolean | null;
  slots_match: boolean | null;
  overall_match: boolean | null;
  error_message: string | null;
  created_at: string;
}

export interface BatchTestTask {
  id: string;
  hotel_code: string;
  file_name: string;
  status: BatchTestTaskStatus;
  total_cases: number;
  executed_cases: number;
  passed_cases: number;
  failed_cases: number;
  unjudged_cases: number;
  parse_error_count: number;
  created_at: string;
  completed_at: string | null;
}

export interface BatchTestTaskListResponse {
  items: BatchTestTask[];
  total: number;
}

export interface BatchTestTaskDetail extends BatchTestTask {
  parse_errors: BatchTestParseError[];
  case_results: BatchTestCaseResult[];
}
