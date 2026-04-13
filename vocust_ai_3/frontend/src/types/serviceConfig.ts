export type SlotType =
  | "text"
  | "number"
  | "single_select"
  | "multi_select"
  | "boolean"
  | "datetime"
  | "location_text";

export type ActionType = "broadcast" | "broadcast_and_manual" | "broadcast_and_end";
export type ValidityType = "permanent" | "fixed_time" | "cycle_time";
export type ServiceExecutionMode = "collect_and_execute" | "manual_transfer";
export type ItemGuideTriggerMode = "missing_quantity" | "first_hit_always";

export interface ServiceExecutionWindow {
  rule_name: string | null;
  mode: ServiceExecutionMode;
  weekdays: number[];
  start_time: string | null;
  end_time: string | null;
  priority: number;
  is_enabled: boolean;
}

export interface ServiceIntentRecord {
  id: string;
  hotel_code: string;
  intent_code: string;
  intent_name: string;
  description: string | null;
  example_utterances: string[];
  priority: number;
  confirmation_template: string;
  completion_template: string;
  more_help_template: string;
  cancel_template: string;
  action_type: ActionType;
  manual_transfer_round: number | null;
  transfer_target_name: string | null;
  transfer_target_number: string | null;
  work_order_type_id: string | null;
  validity_type: ValidityType;
  valid_from: string | null;
  valid_to: string | null;
  execution_windows: ServiceExecutionWindow[];
  is_enabled: boolean;
}

export interface ServiceIntentListResponse {
  items: ServiceIntentRecord[];
  total: number;
}

export interface ServiceIntentPayload {
  intent_code: string;
  intent_name: string;
  description?: string | null;
  example_utterances: string[];
  priority: number;
  confirmation_template: string;
  completion_template: string;
  more_help_template: string;
  cancel_template: string;
  action_type: ActionType;
  manual_transfer_round?: number | null;
  transfer_target_name?: string | null;
  transfer_target_number?: string | null;
  work_order_type_id?: string | null;
  validity_type: ValidityType;
  valid_from?: string | null;
  valid_to?: string | null;
  execution_windows?: ServiceExecutionWindow[];
  is_enabled: boolean;
}

export interface SlotDefinitionRecord {
  id: string;
  hotel_code: string;
  slot_key: string;
  slot_name: string;
  slot_type: SlotType;
  is_multi_value: boolean;
  default_value: string | null;
  enum_options: string[];
  allow_llm_guess: boolean;
  validation_rules: string[];
  follow_up_prompt: string;
  clarify_prompt: string;
  confirm_label: string;
  is_enabled: boolean;
}

export interface SlotDefinitionListResponse {
  items: SlotDefinitionRecord[];
  total: number;
}

export interface SlotDefinitionPayload {
  slot_key: string;
  slot_name: string;
  slot_type: SlotType;
  is_multi_value: boolean;
  default_value?: string | null;
  enum_options: string[];
  allow_llm_guess: boolean;
  validation_rules: string[];
  follow_up_prompt: string;
  clarify_prompt: string;
  confirm_label: string;
  is_enabled: boolean;
}

export interface IntentSlotBindingRecord {
  id: string;
  hotel_code: string;
  service_intent_id: string;
  slot_id: string;
  display_order: number;
  is_required: boolean;
  override_default_value: string | null;
  override_follow_up_prompt: string | null;
  override_clarify_prompt: string | null;
  override_validation_rules: string[];
  is_enabled: boolean;
}

export interface IntentSlotBindingListResponse {
  items: IntentSlotBindingRecord[];
  total: number;
}

export interface IntentSlotBindingPayload {
  service_intent_id: string;
  slot_id: string;
  display_order: number;
  is_required: boolean;
  override_default_value?: string | null;
  override_follow_up_prompt?: string | null;
  override_clarify_prompt?: string | null;
  override_validation_rules: string[];
  is_enabled: boolean;
}

export interface ItemCatalogRecord {
  id: string;
  hotel_code: string;
  item_name: string;
  aliases: string[];
  guide_script: string | null;
  guide_trigger_mode: ItemGuideTriggerMode;
  option_values: string[];
  option_prompt: string | null;
  default_quantity: number;
  max_quantity: number;
  over_limit_script: string;
  out_of_stock_script: string;
  is_enabled: boolean;
}

export interface ItemCatalogListResponse {
  items: ItemCatalogRecord[];
  total: number;
}

export interface ItemCatalogTemplateRecord {
  template_code: string;
  template_name: string;
  source_file: string | null;
  items: ItemCatalogPayload[];
  total: number;
}

export interface ItemCatalogTemplateApplyResponse {
  template_code: string;
  applied_count: number;
  created_count: number;
  updated_count: number;
}

export interface ItemCatalogImportError {
  row_number: number;
  message: string;
}

export interface ItemCatalogImportResponse {
  total_rows: number;
  success_count: number;
  failure_count: number;
  imported_items: ItemCatalogRecord[];
  errors: ItemCatalogImportError[];
}

export interface ItemCatalogPayload {
  item_name: string;
  aliases: string[];
  guide_script?: string | null;
  guide_trigger_mode?: ItemGuideTriggerMode;
  option_values: string[];
  option_prompt?: string | null;
  default_quantity: number;
  max_quantity: number;
  over_limit_script: string;
  out_of_stock_script: string;
  is_enabled: boolean;
}

export interface RetrievalStrategyConfigRecord {
  hotel_code: string;
  focus_guard_enabled: boolean;
  existence_consistency_guard_enabled: boolean;
  object_alias_groups: Record<string, string[]>;
  object_group_labels: Record<string, string>;
  object_query_expansion_templates: Record<string, Record<string, string[]>>;
  existence_query_markers: string[];
  existence_negative_prefixes: string[];
  existence_positive_prefixes: string[];
  existence_positive_hints: string[];
  service_slot_follow_up_templates: Record<string, string[]>;
  service_slot_clarify_templates: Record<string, string[]>;
}

export interface RetrievalStrategyConfigPayload {
  focus_guard_enabled: boolean;
  existence_consistency_guard_enabled: boolean;
  object_alias_groups: Record<string, string[]>;
  object_group_labels: Record<string, string>;
  object_query_expansion_templates: Record<string, Record<string, string[]>>;
  existence_query_markers: string[];
  existence_negative_prefixes: string[];
  existence_positive_prefixes: string[];
  existence_positive_hints: string[];
  service_slot_follow_up_templates: Record<string, string[]>;
  service_slot_clarify_templates: Record<string, string[]>;
}

export interface IndustryPresetSlotRecord {
  slot_key: string;
  slot_name: string;
  slot_type: SlotType;
  is_required_default: boolean;
  description: string | null;
}

export interface IndustryPresetIntentRecord {
  intent_code: string;
  intent_name: string;
  description: string | null;
  slots: IndustryPresetSlotRecord[];
}

export interface IndustryPresetRecord {
  industry_code: string;
  industry_name: string;
  intents: IndustryPresetIntentRecord[];
}

export interface IndustryPresetApplySlotSelectionPayload {
  slot_key: string;
  enabled: boolean;
  is_required?: boolean | null;
}

export interface IndustryPresetApplyIntentSelectionPayload {
  intent_code: string;
  enabled: boolean;
  slot_selections: IndustryPresetApplySlotSelectionPayload[];
}

export interface IndustryPresetApplyPayload {
  intents: IndustryPresetApplyIntentSelectionPayload[];
}

export interface IndustryPresetApplyResponse {
  industry_code: string;
  applied_intent_count: number;
  created_intent_count: number;
  updated_intent_count: number;
  created_slot_count: number;
  updated_slot_count: number;
  created_binding_count: number;
  updated_binding_count: number;
}
