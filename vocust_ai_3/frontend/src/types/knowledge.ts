export type AnswerMode = "rewrite_by_llm" | "fixed_script";
export type ActionType = "broadcast" | "broadcast_and_manual" | "broadcast_and_end";
export type ValidityType = "permanent" | "fixed_time" | "cycle_time";
export type KnowledgeStatus = "draft" | "published" | "inactive";
export type QACategory = "consultation" | "transfer";

export interface QARecord {
  id: string;
  hotel_code: string;
  source_type: string;
  question: string;
  similar_questions: string[];
  standard_answer: string;
  qa_category: QACategory;
  answer_mode: AnswerMode;
  action_type: ActionType;
  manual_transfer_round: number | null;
  transfer_target_name: string | null;
  transfer_target_number: string | null;
  work_order_type_id: string | null;
  validity_type: ValidityType;
  valid_from: string | null;
  valid_to: string | null;
  tags: string[];
  status: KnowledgeStatus;
}

export interface QAListResponse {
  items: QARecord[];
  total: number;
}

export interface QAImportError {
  row_number: number;
  field: string | null;
  message: string;
  raw_value: string | null;
}

export interface QAImportResponse {
  total_rows: number;
  success_count: number;
  failure_count: number;
  imported_items: QARecord[];
  errors: QAImportError[];
}

export interface CollectionImportError {
  sheet_name: string;
  row_number: number;
  field: string | null;
  message: string;
  raw_value: string | null;
}

export interface CollectionImportResponse {
  total_rows: number;
  success_count: number;
  failure_count: number;
  consultation_success_count: number;
  transfer_success_count: number;
  service_success_count: number;
  item_catalog_success_count: number;
  errors: CollectionImportError[];
}

export interface QAPayload {
  question: string;
  similar_questions: string[];
  standard_answer: string;
  qa_category: QACategory;
  answer_mode: AnswerMode;
  action_type: ActionType;
  manual_transfer_round: number | null;
  transfer_target_name?: string | null;
  transfer_target_number?: string | null;
  work_order_type_id?: string | null;
  validity_type: ValidityType;
  valid_from?: string | null;
  valid_to?: string | null;
  tags: string[];
}
