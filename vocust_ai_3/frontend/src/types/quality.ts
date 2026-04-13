import type { DraftRecord } from "./draft";

export type QualityTaskType = "knowledge_audit" | "session_audit" | "uncovered_cluster";
export type QualityTaskStatus = "pending" | "running" | "completed" | "failed";
export type QualityFindingSeverity = "high" | "medium" | "low";
export type QualityFindingCategory =
  | "duplicate_question"
  | "pending_draft"
  | "short_answer"
  | "inactive_knowledge"
  | "expired_knowledge"
  | "fallback_session"
  | "clarification_overuse"
  | "unresolved_service"
  | "document_draft_hit"
  | "answer_accuracy_risk"
  | "intent_recognition_risk"
  | "slot_extraction_risk"
  | "humanization_risk"
  | "knowledge_gap"
  | "uncovered_cluster";
export type ClusterCoverageStatus = "open" | "converted_to_draft";

export type QualityBusinessOpportunityType =
  | "room_booking"
  | "catering_order"
  | "room_upgrade"
  | "stay_extension"
  | "transport_service"
  | "laundry_service"
  | "complaint_recovery"
  | "manual_followup"
  | "other";

export interface QualityTaskSummary {
  total_findings: number;
  high_severity_count: number;
  medium_severity_count: number;
  low_severity_count: number;
  metrics: Record<string, string | number | boolean | null>;
}

export interface QualityFindingRecord {
  id: string;
  task_id: string;
  category: QualityFindingCategory;
  severity: QualityFindingSeverity;
  subject_type: string;
  subject_id: string | null;
  subject_name: string | null;
  title: string;
  detail: string;
  suggestion: string;
  evidence: string[];
}

export interface QualityTaskRecord {
  id: string;
  hotel_code: string;
  task_type: QualityTaskType;
  task_name: string;
  status: QualityTaskStatus;
  scope_note: string | null;
  session_started_from: string | null;
  session_started_to: string | null;
  summary: QualityTaskSummary;
  finding_count: number;
  created_at: string;
  completed_at: string | null;
}

export interface QualityTaskListResponse {
  items: QualityTaskRecord[];
  total: number;
}

export interface QualityTaskDetailRecord extends QualityTaskRecord {
  findings: QualityFindingRecord[];
  session_audit_rows: SessionAuditRowRecord[];
  business_opportunities: QualityBusinessOpportunityRecord[];
  business_opportunity_summary: QualityBusinessOpportunitySummaryRecord;
}

export interface QualityTaskPayload {
  task_type: QualityTaskType;
  task_name?: string | null;
  scope_note?: string | null;
  session_started_from?: string | null;
  session_started_to?: string | null;
  run_async?: boolean;
}

export interface SessionAuditRowRecord {
  id: string;
  task_id: string;
  session_id: string;
  question: string;
  assistant_reply: string;
  recognized_intent: string;
  intent_is_correct: boolean;
  extracted_slots: Record<string, unknown>;
  slot_is_correct: boolean | null;
  vector_retrieval_knowledge: string[];
  vector_retrieval_is_correct: boolean | null;
  root_cause_code: string;
  root_cause_analysis: string;
}

export interface QualityBusinessOpportunityRecord {
  id: string;
  task_id: string;
  session_id: string;
  turn_id: string | null;
  opportunity_type: QualityBusinessOpportunityType;
  opportunity_name: string;
  confidence: number;
  reason: string;
  suggested_action: string;
  source_turn_question: string;
  source_turn_reply: string;
  llm_provider: string | null;
  llm_model: string | null;
  llm_strategy: string;
  llm_error: string | null;
}

export interface QualityBusinessOpportunityCategorySummaryRecord {
  opportunity_type: QualityBusinessOpportunityType;
  opportunity_name: string;
  count: number;
  session_ids: string[];
}

export interface QualityBusinessOpportunitySummaryRecord {
  total_count: number;
  category_count: number;
  category_breakdown: QualityBusinessOpportunityCategorySummaryRecord[];
  summary_text: string;
}

export interface UncoveredClusterRecord {
  id: string;
  hotel_code: string;
  task_id: string;
  cluster_key: string;
  cluster_type: string;
  suggested_question: string;
  suggested_answer: string;
  ask_count: number;
  sample_questions: string[];
  session_ids: string[];
  source_reasons: string[];
  coverage_status: ClusterCoverageStatus;
  linked_draft_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface UncoveredClusterListResponse {
  items: UncoveredClusterRecord[];
  total: number;
}

export interface ClusterConvertToDraftResponse {
  cluster: UncoveredClusterRecord;
  draft: DraftRecord;
}
