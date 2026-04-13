import type {
  ConversationDebugInfo,
  ConversationIntentType,
  ConversationSource,
  ConversationTurnRecord,
  KnowledgeEvidenceRecord,
  ServiceDialogueState,
} from "../types/conversation";

const intentTypeLabels: Record<ConversationIntentType, string> = {
  consultation: "咨询类",
  transfer: "转接类",
  service: "服务类",
  manual_handoff: "转人工类",
  chitchat: "闲聊类",
  fallback: "兜底",
};

const sourceLabels: Record<ConversationSource, string> = {
  qa_pair: "正式问答",
  document_draft: "文档草稿",
  rag: "RAG检索",
  service_fsm: "服务引擎",
  transfer_rule: "主动转接规则",
  chitchat: "闲聊引擎",
  fallback: "兜底人工",
};

const serviceStateLabels: Record<ServiceDialogueState, string> = {
  idle: "空闲",
  intent_identifying: "意图识别",
  slot_filling: "槽位收集",
  clarifying: "澄清中",
  confirming: "确认中",
  completed: "已完成",
  fallback: "兜底",
};

function summarizeSlotKeys(slotValues: Record<string, unknown> | null | undefined) {
  if (!slotValues) {
    return "-";
  }

  const keys = Object.keys(slotValues);
  return keys.length ? keys.join("、") : "-";
}

function summarizeQueuedIntentNames(
  queuedIntents: ConversationDebugInfo["queued_intents"] | null | undefined
) {
  if (!queuedIntents?.length) {
    return "-";
  }

  return queuedIntents.map((item) => item.intent_name).join("、");
}

function summarizeKnowledgeEvidence(evidences: KnowledgeEvidenceRecord[] | null | undefined) {
  if (!evidences?.length) {
    return "无";
  }

  const labels = evidences
    .slice(0, 3)
    .map((item) => item.title || item.knowledge_name || sourceLabels[item.source] || item.source)
    .filter((item) => item && item.trim());

  return labels.length ? `${evidences.length}条（${labels.join("；")}）` : `${evidences.length}条`;
}

interface RouteTraceInput {
  matched_intent_type: ConversationIntentType;
  matched_intent: string;
  source: ConversationSource;
  reply_strategy?: string | null;
  service_state?: ServiceDialogueState | null;
  slot_prompt_source?: string | null;
  slot_prompt_slot_key?: string | null;
  slot_prompt_type?: string | null;
  collected_slots?: Record<string, unknown> | null;
  missing_slots?: string[] | null;
  queued_intents?: ConversationDebugInfo["queued_intents"] | null;
  simulated_action?: { action_type?: string | null } | null;
  llm_provider?: string | null;
  llm_model?: string | null;
  llm_error?: string | null;
  fallback_reason?: string | null;
  clarification_reason?: string | null;
  knowledge_evidences?: KnowledgeEvidenceRecord[] | null;
}

function buildRouteTraceLines(input: RouteTraceInput) {
  const lines: string[] = [];

  const intentTypeLabel = intentTypeLabels[input.matched_intent_type] || input.matched_intent_type;
  const sourceLabel = sourceLabels[input.source] || input.source;

  lines.push(`分类判定：${intentTypeLabel} / ${input.matched_intent || "-"}`);
  lines.push(`命中来源：${sourceLabel}`);
  lines.push(`执行策略：${input.reply_strategy || "-"}`);

  if (input.service_state) {
    lines.push(`服务状态：${serviceStateLabels[input.service_state] || input.service_state}`);
  }

  if (input.slot_prompt_source || input.slot_prompt_slot_key || input.slot_prompt_type) {
    lines.push(
      `当前提问：来源=${input.slot_prompt_source || "-"}，槽位=${input.slot_prompt_slot_key || "-"}，类型=${input.slot_prompt_type || "-"}`
    );
  }

  const collectedSlotSummary = summarizeSlotKeys(input.collected_slots);
  if (collectedSlotSummary !== "-") {
    lines.push(`已收集槽位：${collectedSlotSummary}`);
  }

  if (input.missing_slots?.length) {
    lines.push(`缺失槽位：${input.missing_slots.join("、")}`);
  }

  const queuedIntentSummary = summarizeQueuedIntentNames(input.queued_intents);
  if (queuedIntentSummary !== "-") {
    lines.push(`排队意图：${queuedIntentSummary}`);
  }

  if (input.simulated_action?.action_type) {
    lines.push(`执行动作：${input.simulated_action.action_type}`);
  }

  if (input.clarification_reason) {
    lines.push(`澄清原因：${input.clarification_reason}`);
  }

  if (input.llm_provider || input.llm_model || input.llm_error) {
    const modelText = [input.llm_provider, input.llm_model].filter(Boolean).join("/") || "-";
    const errorText = input.llm_error ? `，异常=${input.llm_error}` : "";
    lines.push(`模型参与：${modelText}${errorText}`);
  }

  lines.push(`知识证据：${summarizeKnowledgeEvidence(input.knowledge_evidences)}`);

  if (input.fallback_reason) {
    lines.push(`兜底原因：${input.fallback_reason}`);
  }

  return lines;
}

export function buildRouteTraceLinesFromDebug(debug: ConversationDebugInfo) {
  return buildRouteTraceLines({
    matched_intent_type: debug.matched_intent_type,
    matched_intent: debug.matched_intent,
    source: debug.source,
    reply_strategy: debug.reply_strategy,
    service_state: debug.service_state,
    slot_prompt_source: debug.slot_prompt_source,
    slot_prompt_slot_key: debug.slot_prompt_slot_key,
    slot_prompt_type: debug.slot_prompt_type,
    collected_slots: debug.collected_slots,
    missing_slots: debug.missing_slots,
    queued_intents: debug.queued_intents,
    simulated_action: debug.simulated_action,
    llm_provider: debug.llm_provider,
    llm_model: debug.llm_model,
    llm_error: debug.llm_error,
    fallback_reason: debug.fallback_reason,
    clarification_reason: debug.clarification_reason,
    knowledge_evidences: debug.knowledge_evidences,
  });
}

export function buildRouteTraceLinesFromTurn(turn: ConversationTurnRecord) {
  return buildRouteTraceLines({
    matched_intent_type: turn.matched_intent_type,
    matched_intent: turn.matched_intent,
    source: turn.source,
    reply_strategy: turn.reply_strategy,
    service_state: turn.service_state,
    slot_prompt_source: turn.slot_prompt_source,
    slot_prompt_slot_key: turn.slot_prompt_slot_key,
    slot_prompt_type: turn.slot_prompt_type,
    collected_slots: turn.slot_values,
    missing_slots: turn.missing_slots,
    queued_intents: [],
    simulated_action: turn.simulated_action,
    llm_provider: turn.llm_provider,
    llm_model: turn.llm_model,
    llm_error: turn.llm_error,
    fallback_reason: turn.fallback_reason,
    clarification_reason: turn.clarification_reason,
    knowledge_evidences: turn.knowledge_evidences ?? [],
  });
}
