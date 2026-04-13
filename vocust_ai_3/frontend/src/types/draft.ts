import type { ActionType, AnswerMode, QARecord } from "./knowledge";

export type DraftStatus = "pending_review" | "published" | "deleted";

export interface DraftRecord {
  id: string;
  hotel_code: string;
  source_document_id: string;
  source_document_name: string;
  question: string;
  standard_answer: string;
  answer_mode: AnswerMode;
  action_type: ActionType;
  tags: string[];
  status: DraftStatus;
  created_at: string;
}

export interface DraftListResponse {
  items: DraftRecord[];
  total: number;
}

export interface DraftPayload {
  question: string;
  standard_answer: string;
  answer_mode: AnswerMode;
  action_type: ActionType;
  tags: string[];
}

export interface DraftBatchPublishPayload {
  draft_ids: string[];
}

export interface DraftBatchPublishFailure {
  draft_id: string;
  reason: string;
}

export interface DraftBatchPublishResponse {
  success_count: number;
  failure_count: number;
  published_items: QARecord[];
  failures: DraftBatchPublishFailure[];
}
