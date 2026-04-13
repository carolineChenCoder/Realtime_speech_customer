import { useQuery } from "@tanstack/react-query";
import {
  Button,
  Card,
  Collapse,
  Col,
  DatePicker,
  Drawer,
  Empty,
  List,
  Progress,
  Row,
  Skeleton,
  Space,
  Statistic,
  Tag,
  Typography,
} from "antd";
import dayjs, { type Dayjs } from "dayjs";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import { useAuth } from "../features/auth/AuthContext";
import { fetchConversationDetail, fetchConversations } from "../services/conversations";
import { fetchQualityTaskDetail, fetchQualityTasks, fetchUncoveredClusters } from "../services/quality";
import type {
  ConversationDetailRecord,
  ConversationIntentType,
  ConversationSessionRecord,
  ConversationSource,
  ConversationTurnRecord,
  KnowledgeEvidenceRecord,
  ServiceDialogueState,
} from "../types/conversation";
import type {
  QualityBusinessOpportunityType,
  QualityBusinessOpportunityRecord,
  QualityBusinessOpportunitySummaryRecord,
  QualityFindingRecord,
  QualityTaskRecord,
} from "../types/quality";

const sourceLabels: Record<ConversationSource, string> = {
  qa_pair: "正式问答",
  document_draft: "文档草稿",
  rag: "RAG检索",
  service_fsm: "服务引擎",
  transfer_rule: "主动转接规则",
  chitchat: "闲聊引擎",
  fallback: "兜底人工",
};

const intentTypeLabels: Record<ConversationIntentType, string> = {
  consultation: "咨询类",
  transfer: "转接类",
  service: "服务类",
  manual_handoff: "转人工类",
  chitchat: "闲聊类",
  fallback: "兜底",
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

const qualityCategoryLabels: Record<string, string> = {
  answer_accuracy_risk: "回复准确性风险",
  intent_recognition_risk: "意图识别风险",
  slot_extraction_risk: "槽位提取风险",
  humanization_risk: "人性化风险",
  knowledge_gap: "知识覆盖缺口",
  fallback_session: "兜底会话",
  unresolved_service: "服务未闭环",
};

const qualitySeverityColors: Record<string, string> = {
  high: "red",
  medium: "gold",
  low: "blue",
};

const qualitySeverityLabels: Record<string, string> = {
  high: "高",
  medium: "中",
  low: "低",
};

const opportunityTypeColors: Record<string, string> = {
  room_booking: "blue",
  catering_order: "green",
  room_upgrade: "geekblue",
  stay_extension: "purple",
  transport_service: "cyan",
  laundry_service: "magenta",
  complaint_recovery: "volcano",
  manual_followup: "gold",
  other: "default",
};

const opportunityTypeLabels: Record<string, string> = {
  room_booking: "订房需求",
  catering_order: "订餐送餐需求",
  room_upgrade: "升级加购机会",
  stay_extension: "续住延退机会",
  transport_service: "接送与叫车需求",
  laundry_service: "洗衣烘干需求",
  complaint_recovery: "投诉补救机会",
  manual_followup: "人工跟进机会",
  other: "其他商机",
};

const ragRetrievalModeLabels: Record<string, string> = {
  hybrid_semantic: "混合语义检索",
  local_lexical: "本地词面检索",
  local_fallback: "本地回退检索",
};

const manualRequestKeywords = ["人工", "真人", "客服", "转人工", "找前台", "找经理"];
const urgeKeywords = ["快点", "尽快", "马上", "催", "等很久", "一直没", "还没来"];
const transferHintKeywords = ["转接", "转人工", "人工", "客服", "前台", "礼宾", "经理"];
const serviceHintKeywords = [
  "送",
  "拿",
  "送来",
  "维修",
  "修",
  "打扫",
  "清扫",
  "叫醒",
  "加床",
  "借",
  "补充",
  "清洁",
];

function normalizeText(value: string | null | undefined) {
  return (value ?? "").trim().toLowerCase();
}

function includesAny(text: string | null | undefined, keywords: string[]) {
  const normalized = normalizeText(text);
  if (!normalized) {
    return false;
  }
  return keywords.some((keyword) => normalized.includes(keyword));
}

function percent(value: number, total: number) {
  if (total <= 0) {
    return 0;
  }
  return (value / total) * 100;
}

function toPercentText(value: number, precision = 1) {
  return `${value.toFixed(precision)}%`;
}

function toDateTime(value?: string | null) {
  if (!value) {
    return "-";
  }
  return new Date(value).toLocaleString("zh-CN", { hour12: false });
}

function deriveSourceBucket(session: ConversationSessionRecord): ConversationSource {
  if (session.current_intent_type === "transfer" || session.current_intent_type === "manual_handoff") {
    return "transfer_rule";
  }
  return session.last_source;
}

function formatScore(value: number | null | undefined) {
  if (typeof value !== "number") {
    return "-";
  }
  return `${Math.round(value * 100)}%`;
}

function shortSessionId(value: string) {
  if (!value) {
    return "-";
  }
  return value.length > 12 ? `${value.slice(0, 8)}...` : value;
}

function formatStructuredValue(value: unknown) {
  if (value === null || value === undefined) {
    return "-";
  }

  if (Array.isArray(value)) {
    if (!value.length) {
      return "-";
    }
    return JSON.stringify(value, null, 2);
  }

  if (typeof value === "object") {
    if (!Object.keys(value as Record<string, unknown>).length) {
      return "-";
    }
    return JSON.stringify(value, null, 2);
  }

  return String(value);
}

function formatRagEmbeddingTag(
  embeddingProvider?: string | null,
  embeddingModel?: string | null,
  embeddingDimension?: number | null
) {
  const provider = embeddingProvider?.trim();
  const model = embeddingModel?.trim();

  if (!provider && !model) {
    return null;
  }

  const base = provider && model ? `${provider}/${model}` : provider || model || "";
  if (!base) {
    return null;
  }
  if (typeof embeddingDimension === "number" && embeddingDimension > 0) {
    return `${base} · ${embeddingDimension}维`;
  }
  return base;
}

interface OpportunityGroup {
  opportunityType: string;
  opportunityName: string;
  sessionIds: string[];
  items: QualityBusinessOpportunityRecord[];
}

interface SystemUncoveredTodo {
  category: "consultation_miss" | "service_miss" | "service_unresolved";
  categoryLabel: string;
  reason: string;
  suggestion: string;
  session: ConversationSessionRecord;
}

type DashboardQuickRangeKey = "today" | "last_7_days" | "last_30_days" | "last_90_days";
type DashboardRangeSelectionKey = DashboardQuickRangeKey | "custom";

const dashboardQuickRangeOptions: Array<{ key: DashboardQuickRangeKey; label: string }> = [
  { key: "today", label: "今天" },
  { key: "last_7_days", label: "最近7天" },
  { key: "last_30_days", label: "最近30天" },
  { key: "last_90_days", label: "最近90天" },
];

function buildQuickRange(key: DashboardQuickRangeKey): [Dayjs, Dayjs] {
  const now = dayjs();
  switch (key) {
    case "today":
      return [now.startOf("day"), now.endOf("day")];
    case "last_7_days":
      return [now.subtract(6, "day").startOf("day"), now.endOf("day")];
    case "last_90_days":
      return [now.subtract(89, "day").startOf("day"), now.endOf("day")];
    case "last_30_days":
    default:
      return [now.subtract(29, "day").startOf("day"), now.endOf("day")];
  }
}

function normalizeRange(range: [Dayjs, Dayjs]): [Dayjs, Dayjs] {
  const [start, end] = range;
  if (start.isAfter(end)) {
    return [end.startOf("day"), start.endOf("day")];
  }
  return [start.startOf("day"), end.endOf("day")];
}

function toTimestamp(value?: string | null) {
  if (!value) {
    return null;
  }
  const timestamp = new Date(value).getTime();
  if (Number.isNaN(timestamp)) {
    return null;
  }
  return timestamp;
}

function inTimestampRange(value: string | null | undefined, startMs: number, endMs: number) {
  const timestamp = toTimestamp(value);
  if (timestamp === null) {
    return false;
  }
  return timestamp >= startMs && timestamp <= endMs;
}

export function DashboardPage() {
  const { currentHotel, user } = useAuth();
  const navigate = useNavigate();
  const [drawerSessionId, setDrawerSessionId] = useState<string | null>(null);
  const [drawerFocusTurnId, setDrawerFocusTurnId] = useState<string | null>(null);
  const [activeQuickRangeKey, setActiveQuickRangeKey] = useState<DashboardRangeSelectionKey>("last_30_days");
  const [timeRange, setTimeRange] = useState<[Dayjs, Dayjs]>(() => buildQuickRange("last_30_days"));

  const conversationsQuery = useQuery({
    queryKey: ["dashboard", "conversations", currentHotel?.code],
    queryFn: () =>
      fetchConversations({
        page: 1,
        page_size: 2000,
      }),
  });

  const qualityTasksQuery = useQuery({
    queryKey: ["dashboard", "quality", "tasks", currentHotel?.code],
    queryFn: fetchQualityTasks,
  });

  const clustersQuery = useQuery({
    queryKey: ["dashboard", "quality", "clusters", currentHotel?.code],
    queryFn: fetchUncoveredClusters,
  });

  const rangeBoundary = useMemo(() => {
    const [start, end] = normalizeRange(timeRange);
    return {
      start,
      end,
      startMs: start.valueOf(),
      endMs: end.valueOf(),
    };
  }, [timeRange]);

  const conversations = useMemo(() => {
    const items = conversationsQuery.data?.items ?? [];
    return items.filter((item) => inTimestampRange(item.created_at, rangeBoundary.startMs, rangeBoundary.endMs));
  }, [conversationsQuery.data?.items, rangeBoundary.endMs, rangeBoundary.startMs]);

  const completedQualityTasksInRange = useMemo(() => {
    const items = qualityTasksQuery.data?.items ?? [];
    const completed = items.filter(
      (item) =>
        item.status === "completed" &&
        inTimestampRange(item.completed_at ?? item.created_at, rangeBoundary.startMs, rangeBoundary.endMs)
    );
    if (!completed.length) {
      return [] as QualityTaskRecord[];
    }
    return [...completed].sort(
      (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
    ) as QualityTaskRecord[];
  }, [qualityTasksQuery.data?.items, rangeBoundary.endMs, rangeBoundary.startMs]);

  const latestCompletedQualityTask = completedQualityTasksInRange[0] ?? null;

  const latestQualityTaskDetailQuery = useQuery({
    queryKey: ["dashboard", "quality", "detail", latestCompletedQualityTask?.id],
    queryFn: () => fetchQualityTaskDetail(latestCompletedQualityTask!.id),
    enabled: Boolean(latestCompletedQualityTask?.id),
  });

  const conversationDetailQuery = useQuery({
    queryKey: ["dashboard", "conversation-detail", drawerSessionId],
    queryFn: () => fetchConversationDetail(drawerSessionId as string),
    enabled: Boolean(drawerSessionId),
  });

  const findings = latestQualityTaskDetailQuery.data?.findings ?? [];
  const openClusters = (clustersQuery.data?.items ?? []).filter(
    (item) =>
      item.coverage_status === "open" && inTimestampRange(item.created_at, rangeBoundary.startMs, rangeBoundary.endMs)
  );
  const businessOpportunities = latestQualityTaskDetailQuery.data?.business_opportunities ?? [];

  const funnelMetrics = useMemo(() => {
    const totalConversations = conversations.length;
    const proactiveTransferSessions = conversations.filter(
      (item) => item.current_intent_type === "transfer" || item.current_intent_type === "manual_handoff"
    );
    const passiveFallbackSessions = conversations.filter((item) => item.current_intent_type === "fallback");
    const manualTransferCount = proactiveTransferSessions.length + passiveFallbackSessions.length;
    const aiResolvedCount = Math.max(totalConversations - manualTransferCount, 0);
    const serviceSessions = conversations.filter((item) => item.current_intent_type === "service");
    const serviceClosedCount = serviceSessions.filter((item) => item.dialogue_state === "completed").length;
    const avgTurns =
      totalConversations > 0
        ? conversations.reduce((acc, item) => acc + item.turn_count, 0) / totalConversations
        : 0;

    return {
      totalConversations,
      aiResolvedCount,
      aiResolvedRate: percent(aiResolvedCount, totalConversations),
      manualTransferCount,
      manualTransferRate: percent(manualTransferCount, totalConversations),
      serviceSessionsCount: serviceSessions.length,
      serviceClosedCount,
      serviceClosedRate: percent(serviceClosedCount, serviceSessions.length),
      avgTurns,
      highRiskCount: findings.filter((item) => item.severity === "high").length,
    };
  }, [conversations, findings]);

  const sourceDistribution = useMemo(() => {
    const total = conversations.length;
    const sourceCounter = conversations.reduce<Record<ConversationSource, number>>((acc, item) => {
      const sourceBucket = deriveSourceBucket(item);
      acc[sourceBucket] = (acc[sourceBucket] ?? 0) + 1;
      return acc;
    }, {} as Record<ConversationSource, number>);

    return (Object.entries(sourceCounter) as Array<[ConversationSource, number]>)
      .map(([source, count]) => ({
        source,
        count,
        ratio: percent(count, total),
      }))
      .sort((a, b) => b.count - a.count);
  }, [conversations]);

  const serviceMetrics = useMemo(() => {
    const serviceSessions = conversations.filter((item) => item.current_intent_type === "service");
    const pendingSlotCount = serviceSessions.filter((item) => item.missing_slots.length > 0).length;
    const unresolvedByQuality = findings.filter((item) => item.category === "unresolved_service").length;

    const intentCounter = serviceSessions.reduce<Record<string, number>>((acc, item) => {
      const key = item.current_intent || "未命名服务";
      acc[key] = (acc[key] ?? 0) + 1;
      return acc;
    }, {});

    const topServiceTypes = Object.entries(intentCounter)
      .map(([name, count]) => ({ name, count }))
      .sort((a, b) => b.count - a.count)
      .slice(0, 6);

    return {
      serviceSessionCount: serviceSessions.length,
      pendingSlotCount,
      unresolvedByQuality,
      unresolvedRate: percent(unresolvedByQuality, serviceSessions.length),
      topServiceTypes,
    };
  }, [conversations, findings]);

  const handoffMetrics = useMemo(() => {
    const proactiveTransferSessions = conversations.filter(
      (item) => item.current_intent_type === "transfer" || item.current_intent_type === "manual_handoff"
    );
    const passiveFallbackSessions = conversations.filter((item) => item.current_intent_type === "fallback");
    let userRequestManualCount = 0;
    let urgeManualCount = 0;
    let otherManualCount = 0;

    userRequestManualCount += proactiveTransferSessions.length;

    passiveFallbackSessions.forEach((session) => {
      if (includesAny(session.last_user_message, manualRequestKeywords)) {
        userRequestManualCount += 1;
      } else if (includesAny(session.last_user_message, urgeKeywords)) {
        urgeManualCount += 1;
      } else {
        otherManualCount += 1;
      }
    });

    const knowledgeGapCount = findings.filter((item) => item.category === "knowledge_gap").length;

    return {
      total: proactiveTransferSessions.length + passiveFallbackSessions.length,
      userRequestManualCount,
      urgeManualCount,
      otherManualCount,
      knowledgeGapCount,
    };
  }, [conversations, findings]);

  const uncoveredClusterTodos = useMemo(() => {
    return [...openClusters]
      .sort((a, b) => b.ask_count - a.ask_count)
      .slice(0, 6);
  }, [openClusters]);

  const systemUncovered = useMemo(() => {
    const todosMap = new Map<string, SystemUncoveredTodo>();
    let consultationMissCount = 0;
    let serviceMissCount = 0;
    let serviceUnresolvedCount = 0;

    const addTodo = (todo: SystemUncoveredTodo) => {
      if (!todosMap.has(todo.session.id)) {
        todosMap.set(todo.session.id, todo);
      }
    };

    conversations.forEach((session) => {
      const sourceBucket = deriveSourceBucket(session);
      const userMessage = normalizeText(session.last_user_message);
      const fallbackLike = sourceBucket === "fallback" || session.current_intent_type === "fallback";
      const looksLikeTransfer = includesAny(userMessage, transferHintKeywords);
      const looksLikeServiceRequest = includesAny(userMessage, serviceHintKeywords);

      if (
        fallbackLike &&
        !looksLikeTransfer &&
        !looksLikeServiceRequest &&
        (session.current_intent_type === "consultation" || session.current_intent_type === "fallback")
      ) {
        consultationMissCount += 1;
        addTodo({
          category: "consultation_miss",
          categoryLabel: "咨询未覆盖",
          reason: "咨询请求未命中正式问答/RAG，回落到兜底。",
          suggestion: "补充问答对或文档知识，并为高频问法增加同义问句。",
          session,
        });
      }

      if (fallbackLike && looksLikeServiceRequest && !looksLikeTransfer) {
        serviceMissCount += 1;
        addTodo({
          category: "service_miss",
          categoryLabel: "服务未覆盖",
          reason: "用户表达像服务诉求，但未命中服务意图。",
          suggestion: "补充服务意图示例语句/词典映射，降低服务类漏识别。",
          session,
        });
      }

      if (session.current_intent_type === "service" && session.dialogue_state !== "completed") {
        serviceUnresolvedCount += 1;
        addTodo({
          category: "service_unresolved",
          categoryLabel: "服务未闭环",
          reason: `服务会话状态为 ${serviceStateLabels[session.dialogue_state] ?? session.dialogue_state}。`,
          suggestion: "检查槽位绑定和追问顺序，减少重复追问并提升闭环率。",
          session,
        });
      }
    });

    const todos = Array.from(todosMap.values())
      .sort((a, b) => new Date(b.session.updated_at).getTime() - new Date(a.session.updated_at).getTime())
      .slice(0, 8);

    return {
      todos,
      total: todosMap.size,
      consultationMissCount,
      serviceMissCount,
      serviceUnresolvedCount,
    };
  }, [conversations]);

  const riskTodoList = useMemo(() => {
    return findings
      .filter((item) => item.severity === "high" || item.severity === "medium")
      .sort((a, b) => {
        if (a.severity === b.severity) {
          return 0;
        }
        if (a.severity === "high") {
          return -1;
        }
        return 1;
      })
      .slice(0, 6);
  }, [findings]);

  const opportunitySummary = useMemo<QualityBusinessOpportunitySummaryRecord>(() => {
    const summary = latestQualityTaskDetailQuery.data?.business_opportunity_summary;
    const fallbackCategoryMap = new Map<
      QualityBusinessOpportunityType,
      {
        opportunity_type: QualityBusinessOpportunityType;
        opportunity_name: string;
        session_ids: string[];
      }
    >();
    businessOpportunities.forEach((item) => {
      const existing = fallbackCategoryMap.get(item.opportunity_type);
      if (!existing) {
        fallbackCategoryMap.set(item.opportunity_type, {
          opportunity_type: item.opportunity_type,
          opportunity_name: item.opportunity_name || opportunityTypeLabels[item.opportunity_type] || item.opportunity_type,
          session_ids: [item.session_id],
        });
        return;
      }
      if (!existing.session_ids.includes(item.session_id)) {
        existing.session_ids.push(item.session_id);
      }
    });
    const fallbackCategoryBreakdown = Array.from(fallbackCategoryMap.values()).map((item) => ({
      opportunity_type: item.opportunity_type,
      opportunity_name: item.opportunity_name,
      count: item.session_ids.length,
      session_ids: item.session_ids,
    }));
    const fallbackCategoryCount = fallbackCategoryBreakdown.length;
    const fallbackSummaryText = businessOpportunities.length
      ? `为酒店发现 ${businessOpportunities.length} 条商机，涉及 ${fallbackCategoryCount} 个分类。`
      : "本次质检暂未识别到明确商机。";

    return {
      total_count: summary?.total_count ?? businessOpportunities.length,
      category_count: summary?.category_count ?? fallbackCategoryCount,
      category_breakdown: summary?.category_breakdown?.length
        ? summary.category_breakdown
        : fallbackCategoryBreakdown,
      summary_text: summary?.summary_text || fallbackSummaryText,
    };
  }, [latestQualityTaskDetailQuery.data?.business_opportunity_summary, businessOpportunities]);

  const opportunityGroups = useMemo(() => {
    const grouped = new Map<string, OpportunityGroup>();

    businessOpportunities.forEach((item) => {
      const key = item.opportunity_type;
      const existing = grouped.get(key);
      if (!existing) {
        grouped.set(key, {
          opportunityType: item.opportunity_type,
          opportunityName: item.opportunity_name || opportunityTypeLabels[item.opportunity_type] || item.opportunity_type,
          sessionIds: [item.session_id],
          items: [item],
        });
        return;
      }

      existing.items.push(item);
      if (!existing.sessionIds.includes(item.session_id)) {
        existing.sessionIds.push(item.session_id);
      }
    });

    const summaryOrder = new Map<string, number>();
    opportunitySummary.category_breakdown.forEach((item, index) => {
      summaryOrder.set(item.opportunity_type, index);
    });

    return Array.from(grouped.values())
      .map((group) => ({
        ...group,
        items: [...group.items].sort((a, b) => b.confidence - a.confidence),
      }))
      .sort((a, b) => {
        const rankA = summaryOrder.get(a.opportunityType);
        const rankB = summaryOrder.get(b.opportunityType);
        if (typeof rankA === "number" && typeof rankB === "number" && rankA !== rankB) {
          return rankA - rankB;
        }
        if (typeof rankA === "number") {
          return -1;
        }
        if (typeof rankB === "number") {
          return 1;
        }
        if (b.items.length !== a.items.length) {
          return b.items.length - a.items.length;
        }
        return b.sessionIds.length - a.sessionIds.length;
      });
  }, [businessOpportunities, opportunitySummary.category_breakdown]);

  const recommendations = useMemo(() => {
    const items: string[] = [];

    if (funnelMetrics.manualTransferRate >= 35) {
      items.push("转人工率偏高，建议优先处理高频知识缺口，并将未覆盖聚类批量转草稿。");
    }
    if (serviceMetrics.unresolvedRate >= 15 || serviceMetrics.pendingSlotCount >= 5) {
      items.push("服务会话闭环压力偏大，建议优化服务意图槽位追问顺序，减少重复澄清。");
    }
    if (funnelMetrics.highRiskCount > 0) {
      items.push("存在高风险质检问题，建议先修复准确性与意图识别相关口径。");
    }
    if (handoffMetrics.userRequestManualCount >= 3) {
      items.push("用户主动要求人工较多，建议优化首轮回复可执行性并提升亲和度。");
    }
    if (openClusters.length >= 3) {
      items.push("未覆盖聚类待处理较多，建议建立每周知识补齐节奏并跟踪命中提升。");
    }
    if (systemUncovered.total >= 3) {
      items.push("系统已发现多个未覆盖会话，建议结合会话中心逐条回看并优先修复高频问题。");
    }
    if (opportunitySummary.total_count > 0) {
      items.push("商机线索已识别，建议每日跟进高置信会话并回填转化状态，形成闭环评估。");
    }
    if (!items.length) {
      items.push("当前运行状态稳定，建议保持例行质检与知识更新频率。");
    }

    return items.slice(0, 5);
  }, [
    funnelMetrics.manualTransferRate,
    serviceMetrics.unresolvedRate,
    serviceMetrics.pendingSlotCount,
    funnelMetrics.highRiskCount,
    handoffMetrics.userRequestManualCount,
    openClusters.length,
    systemUncovered.total,
    opportunitySummary.total_count,
  ]);

  const handleQuickRangeChange = (key: DashboardQuickRangeKey) => {
    setActiveQuickRangeKey(key);
    setTimeRange(buildQuickRange(key));
  };

  const handleRangeChange = (values: [Dayjs | null, Dayjs | null] | null) => {
    if (!values || !values[0] || !values[1]) {
      const fallbackRange = buildQuickRange("last_30_days");
      setActiveQuickRangeKey("last_30_days");
      setTimeRange(fallbackRange);
      return;
    }

    setActiveQuickRangeKey("custom");
    setTimeRange(normalizeRange([values[0], values[1]]));
  };

  const openConversationDrawer = (sessionId: string, turnId?: string | null) => {
    setDrawerSessionId(sessionId);
    setDrawerFocusTurnId(turnId ?? null);
  };

  const closeConversationDrawer = () => {
    setDrawerSessionId(null);
    setDrawerFocusTurnId(null);
  };

  useEffect(() => {
    if (!drawerFocusTurnId || !drawerSessionId) {
      return;
    }

    const timer = window.setTimeout(() => {
      const element = document.getElementById(`dashboard-turn-${drawerFocusTurnId}`);
      element?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 80);

    return () => window.clearTimeout(timer);
  }, [drawerFocusTurnId, drawerSessionId, conversationDetailQuery.data]);

  const isLoading =
    conversationsQuery.isLoading || qualityTasksQuery.isLoading || clustersQuery.isLoading;

  const renderConversationTurns = (turns: ConversationTurnRecord[], focusTurnId?: string | null) => {
    if (!turns.length) {
      return <Empty description="该会话暂无轮次数据" />;
    }

    return (
      <div
        style={{
          minHeight: 260,
          border: "1px solid #f0f0f0",
          borderRadius: 12,
          padding: 16,
          background: "#fafafa",
          display: "flex",
          flexDirection: "column",
          gap: 12,
        }}
      >
        {turns.map((turn) => {
          const isFocused = Boolean(focusTurnId) && turn.id === focusTurnId;
          const knowledgeEvidences = turn.knowledge_evidences ?? [];

          const analysisPanelItems = [
            {
              key: "reply-analysis",
              label: "回复分析",
              children: (
                <Space wrap size={[6, 6]}>
                  <Tag>{intentTypeLabels[turn.matched_intent_type]}</Tag>
                  <Tag color="gold">{sourceLabels[turn.source]}</Tag>
                  <Tag>{turn.matched_intent || "未命名意图"}</Tag>
                  <Tag>置信度: {formatScore(turn.confidence)}</Tag>
                  {turn.reply_strategy ? <Tag>策略: {turn.reply_strategy}</Tag> : null}
                  {turn.fallback_reason ? <Tag color="volcano">兜底原因: {turn.fallback_reason}</Tag> : null}
                  {turn.llm_provider || turn.llm_model ? (
                    <Tag color="purple">
                      模型: {[turn.llm_provider, turn.llm_model].filter(Boolean).join("/") || "-"}
                    </Tag>
                  ) : null}
                  {turn.llm_error ? <Tag color="red">模型异常: {turn.llm_error}</Tag> : null}
                </Space>
              ),
            },
            {
              key: "slot-analysis",
              label: "意图与槽位",
              children: (
                <Space direction="vertical" size={8} style={{ width: "100%" }}>
                  <Space wrap size={[6, 6]}>
                    {turn.service_state ? (
                      <Tag color="blue">{serviceStateLabels[turn.service_state] ?? turn.service_state}</Tag>
                    ) : null}
                    {turn.clarification_reason ? <Tag color="orange">澄清原因: {turn.clarification_reason}</Tag> : null}
                    {turn.slot_prompt_source ? <Tag>提问来源: {turn.slot_prompt_source}</Tag> : null}
                    {turn.slot_prompt_type ? <Tag>提问类型: {turn.slot_prompt_type}</Tag> : null}
                    {turn.slot_prompt_slot_key ? <Tag>目标槽位: {turn.slot_prompt_slot_key}</Tag> : null}
                  </Space>
                  <Typography.Text type="secondary">已提取槽位</Typography.Text>
                  <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>{formatStructuredValue(turn.slot_values)}</pre>
                  <Typography.Text type="secondary">缺失槽位</Typography.Text>
                  <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>{formatStructuredValue(turn.missing_slots)}</pre>
                </Space>
              ),
            },
            {
              key: "knowledge-source",
              label: "知识来源",
              children: (
                <Space direction="vertical" size={8} style={{ width: "100%" }}>
                  <Space wrap size={[6, 6]}>
                    <Tag color="gold">来源: {sourceLabels[turn.source]}</Tag>
                    {turn.knowledge_name ? <Tag color="blue">知识: {turn.knowledge_name}</Tag> : null}
                    {turn.knowledge_id ? <Tag>ID: {turn.knowledge_id}</Tag> : null}
                  </Space>

                  {knowledgeEvidences.length ? (
                    knowledgeEvidences.map((evidenceItem: KnowledgeEvidenceRecord, index: number) => (
                      <div
                        key={`${turn.id}-evidence-${index}`}
                        style={{
                          border: "1px solid #f0f0f0",
                          borderRadius: 8,
                          padding: "8px 10px",
                          background: "#fafafa",
                        }}
                      >
                        <Space size={[6, 6]} wrap>
                          <Tag color="geekblue">{sourceLabels[evidenceItem.source]}</Tag>
                          {evidenceItem.source === "rag" && evidenceItem.retrieval_mode ? (
                            <Tag color="purple">
                              {ragRetrievalModeLabels[evidenceItem.retrieval_mode] ?? evidenceItem.retrieval_mode}
                            </Tag>
                          ) : null}
                          {evidenceItem.source === "rag" ? (
                            (() => {
                              const ragEmbeddingTag = formatRagEmbeddingTag(
                                evidenceItem.embedding_provider,
                                evidenceItem.embedding_model,
                                evidenceItem.embedding_dimension
                              );
                              return ragEmbeddingTag ? <Tag color="magenta">向量: {ragEmbeddingTag}</Tag> : null;
                            })()
                          ) : null}
                          {evidenceItem.title ? <Typography.Text strong>{evidenceItem.title}</Typography.Text> : null}
                          <Typography.Text type="secondary">匹配度: {formatScore(evidenceItem.score)}</Typography.Text>
                        </Space>
                        <Typography.Paragraph style={{ margin: "8px 0 0", whiteSpace: "pre-wrap" }}>
                          {evidenceItem.content}
                        </Typography.Paragraph>
                      </div>
                    ))
                  ) : (
                    <Typography.Text type="secondary">当前会话详情未记录该轮知识证据明细。</Typography.Text>
                  )}
                </Space>
              ),
            },
          ];

          return (
            <div
              id={`dashboard-turn-${turn.id}`}
              key={turn.id}
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 8,
                border: isFocused ? "2px solid #faad14" : "1px solid transparent",
                background: isFocused ? "#fffbe6" : "transparent",
                borderRadius: 10,
                padding: isFocused ? 10 : 0,
              }}
            >
              <div style={{ display: "flex", justifyContent: "flex-end" }}>
                <div
                  style={{
                    maxWidth: "86%",
                    background: "#1677ff",
                    color: "#ffffff",
                    border: "none",
                    borderRadius: 12,
                    padding: "10px 12px",
                  }}
                >
                  <Typography.Text style={{ display: "block", whiteSpace: "pre-wrap", color: "#ffffff" }}>
                    {turn.user_message}
                  </Typography.Text>
                  <Typography.Text style={{ fontSize: 12, color: "#dbeafe" }}>
                    {isFocused ? <Tag color="gold" style={{ marginInlineEnd: 6 }}>本轮</Tag> : null}
                    用户 · {toDateTime(turn.created_at)}
                  </Typography.Text>
                </div>
              </div>

              <div style={{ display: "flex", justifyContent: "flex-start" }}>
                <div
                  style={{
                    maxWidth: "86%",
                    background: "#ffffff",
                    color: "rgba(0, 0, 0, 0.88)",
                    border: "1px solid #f0f0f0",
                    borderRadius: 12,
                    padding: "10px 12px",
                  }}
                >
                  <Typography.Text style={{ display: "block", whiteSpace: "pre-wrap" }}>
                    {turn.assistant_message}
                  </Typography.Text>
                  <Space wrap size={[6, 6]} style={{ marginTop: 8 }}>
                    <Tag>{intentTypeLabels[turn.matched_intent_type]}</Tag>
                    <Tag color="gold">{sourceLabels[turn.source]}</Tag>
                    {turn.matched_intent ? <Tag>{turn.matched_intent}</Tag> : null}
                  </Space>
                  <Typography.Text type="secondary" style={{ fontSize: 12, display: "block", marginTop: 6 }}>
                    {isFocused ? <Tag color="gold" style={{ marginInlineEnd: 6 }}>本轮</Tag> : null}
                    AI · {toDateTime(turn.created_at)}
                  </Typography.Text>
                  <Collapse size="small" style={{ marginTop: 10, background: "transparent" }} items={analysisPanelItems} />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  const conversationDetail = conversationDetailQuery.data as ConversationDetailRecord | undefined;

  return (
    <div>
      <Typography.Title level={2}>项目概览</Typography.Title>
      <Typography.Paragraph type="secondary">
        参考运营分析报表口径，当前以会话明细/质检明细聚合展示；后续接入电话与工单数据后可无缝替换为真实生产指标。
      </Typography.Paragraph>

      <Card size="small" style={{ marginBottom: 16 }}>
        <Space direction="vertical" size={12} style={{ width: "100%" }}>
          <Space wrap size={[8, 8]}>
            <Typography.Text strong>统计时间范围</Typography.Text>
            {dashboardQuickRangeOptions.map((item) => (
              <Button
                key={item.key}
                type={activeQuickRangeKey === item.key ? "primary" : "default"}
                size="small"
                onClick={() => handleQuickRangeChange(item.key)}
              >
                {item.label}
              </Button>
            ))}
          </Space>
          <Space wrap size={[8, 8]}>
            <DatePicker.RangePicker
              value={timeRange}
              onChange={(values) => handleRangeChange(values as [Dayjs | null, Dayjs | null] | null)}
              allowClear={false}
              style={{ minWidth: 320 }}
              presets={dashboardQuickRangeOptions.map((item) => ({
                label: item.label,
                value: buildQuickRange(item.key),
              }))}
            />
            <Tag color="blue">
              当前窗口：{rangeBoundary.start.format("YYYY-MM-DD")} ~ {rangeBoundary.end.format("YYYY-MM-DD")}
            </Tag>
            <Tag color="purple">命中质检任务：{completedQualityTasksInRange.length}</Tag>
          </Space>
        </Space>
      </Card>

      <Card title="AI会话数据（当前口径）">
        <Row gutter={[12, 12]}>
          <Col xs={24} sm={12} md={8} xl={4}>
            <Card size="small">
              <Statistic title="会话总量" value={funnelMetrics.totalConversations} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={4}>
            <Card size="small">
              <Statistic title="AI自助解决量" value={funnelMetrics.aiResolvedCount} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={4}>
            <Card size="small">
              <Statistic title="AI自助解决率" value={funnelMetrics.aiResolvedRate} precision={1} suffix="%" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={4}>
            <Card size="small">
              <Statistic title="转人工量" value={funnelMetrics.manualTransferCount} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={4}>
            <Card size="small">
              <Statistic title="转人工率" value={funnelMetrics.manualTransferRate} precision={1} suffix="%" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={4}>
            <Card size="small">
              <Statistic title="平均会话轮次" value={funnelMetrics.avgTurns} precision={1} suffix="轮" />
            </Card>
          </Col>
        </Row>

        <Row gutter={[16, 16]} style={{ marginTop: 12 }}>
          <Col xs={24} xl={12}>
            <Card size="small" title="会话漏斗">
              <Space direction="vertical" style={{ width: "100%" }} size={10}>
                <div>
                  <Space style={{ width: "100%", justifyContent: "space-between" }}>
                    <Typography.Text>总会话</Typography.Text>
                    <Typography.Text strong>{funnelMetrics.totalConversations}</Typography.Text>
                  </Space>
                  <Progress percent={100} showInfo={false} strokeColor="#1677ff" />
                </div>
                <div>
                  <Space style={{ width: "100%", justifyContent: "space-between" }}>
                    <Typography.Text>AI自助解决</Typography.Text>
                    <Typography.Text strong>
                      {funnelMetrics.aiResolvedCount} / {toPercentText(funnelMetrics.aiResolvedRate)}
                    </Typography.Text>
                  </Space>
                  <Progress
                    percent={Number(funnelMetrics.aiResolvedRate.toFixed(1))}
                    showInfo={false}
                    strokeColor="#13c2c2"
                  />
                </div>
                <div>
                  <Space style={{ width: "100%", justifyContent: "space-between" }}>
                    <Typography.Text>服务闭环</Typography.Text>
                    <Typography.Text strong>
                      {funnelMetrics.serviceClosedCount} / {toPercentText(funnelMetrics.serviceClosedRate)}
                    </Typography.Text>
                  </Space>
                  <Progress
                    percent={Number(funnelMetrics.serviceClosedRate.toFixed(1))}
                    showInfo={false}
                    strokeColor="#52c41a"
                  />
                </div>
              </Space>
            </Card>
          </Col>
          <Col xs={24} xl={12}>
            <Card size="small" title="运行健康">
              {isLoading ? (
                <Skeleton active paragraph={{ rows: 4 }} />
              ) : (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Space wrap>
                    <Tag color="blue">当前用户：{user?.display_name ?? "-"}</Tag>
                    <Tag color="cyan">当前酒店：{currentHotel?.name ?? "-"}</Tag>
                    <Tag color="purple">待处理未覆盖聚类：{openClusters.length}</Tag>
                    <Tag color="magenta">系统自发现未覆盖：{systemUncovered.total}</Tag>
                    <Tag color="red">高风险问题：{funnelMetrics.highRiskCount}</Tag>
                  </Space>
                  <div>
                    <Typography.Text strong>命中来源分布</Typography.Text>
                    <div style={{ marginTop: 8 }}>
                      {sourceDistribution.length ? (
                        sourceDistribution.map((item) => (
                          <div key={item.source} style={{ marginBottom: 10 }}>
                            <Space style={{ width: "100%", justifyContent: "space-between", marginBottom: 4 }}>
                              <Typography.Text>{sourceLabels[item.source] ?? item.source}</Typography.Text>
                              <Typography.Text type="secondary">
                                {item.count} / {toPercentText(item.ratio)}
                              </Typography.Text>
                            </Space>
                            <Progress percent={Number(item.ratio.toFixed(1))} showInfo={false} size="small" />
                          </div>
                        ))
                      ) : (
                        <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无会话数据" />
                      )}
                    </div>
                  </div>
                </Space>
              )}
            </Card>
          </Col>
        </Row>
      </Card>

      <Card title="AI服务工单数据（当前口径）" style={{ marginTop: 16 }}>
        <Row gutter={[12, 12]}>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="服务会话量" value={serviceMetrics.serviceSessionCount} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="服务闭环量" value={funnelMetrics.serviceClosedCount} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="服务闭环率" value={funnelMetrics.serviceClosedRate} precision={1} suffix="%" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="服务未闭环率" value={serviceMetrics.unresolvedRate} precision={1} suffix="%" />
            </Card>
          </Col>
        </Row>

        <Row gutter={[16, 16]} style={{ marginTop: 12 }}>
          <Col xs={24} xl={14}>
            <Card size="small" title="服务类型 TOP">
              {serviceMetrics.topServiceTypes.length ? (
                serviceMetrics.topServiceTypes.map((item) => (
                  <div key={item.name} style={{ marginBottom: 10 }}>
                    <Space style={{ width: "100%", justifyContent: "space-between", marginBottom: 4 }}>
                      <Typography.Text>{item.name}</Typography.Text>
                      <Typography.Text type="secondary">{item.count}</Typography.Text>
                    </Space>
                    <Progress
                      percent={Number(percent(item.count, serviceMetrics.serviceSessionCount).toFixed(1))}
                      showInfo={false}
                      strokeColor="#faad14"
                    />
                  </div>
                ))
              ) : (
                <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无服务会话数据" />
              )}
            </Card>
          </Col>
          <Col xs={24} xl={10}>
            <Card size="small" title="服务风险摘要">
              <Space direction="vertical" style={{ width: "100%" }}>
                <Tag color="gold">待补槽位会话：{serviceMetrics.pendingSlotCount}</Tag>
                <Tag color="red">质检判定未闭环：{serviceMetrics.unresolvedByQuality}</Tag>
                <Typography.Text type="secondary">
                  当前口径基于文本会话和质检结果，后续可直接替换为真实工单时长、超时率和完成时效指标。
                </Typography.Text>
              </Space>
            </Card>
          </Col>
        </Row>
      </Card>

      <Card title="AI转人工分析（当前口径）" style={{ marginTop: 16 }}>
        <Row gutter={[12, 12]}>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="转人工总量" value={handoffMetrics.total} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="用户主动要求人工" value={handoffMetrics.userRequestManualCount} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="催促导致转人工" value={handoffMetrics.urgeManualCount} suffix="条" />
            </Card>
          </Col>
          <Col xs={24} sm={12} md={8} xl={6}>
            <Card size="small">
              <Statistic title="知识缺口风险" value={handoffMetrics.knowledgeGapCount} suffix="项" />
            </Card>
          </Col>
        </Row>

        <Card size="small" title="转人工原因分布" style={{ marginTop: 12 }}>
          {handoffMetrics.total ? (
            <Space direction="vertical" style={{ width: "100%" }} size={10}>
              <div>
                <Space style={{ width: "100%", justifyContent: "space-between" }}>
                  <Typography.Text>用户主动要求人工</Typography.Text>
                  <Typography.Text type="secondary">
                    {handoffMetrics.userRequestManualCount} /{" "}
                    {toPercentText(percent(handoffMetrics.userRequestManualCount, handoffMetrics.total))}
                  </Typography.Text>
                </Space>
                <Progress
                  percent={Number(percent(handoffMetrics.userRequestManualCount, handoffMetrics.total).toFixed(1))}
                  showInfo={false}
                />
              </div>
              <div>
                <Space style={{ width: "100%", justifyContent: "space-between" }}>
                  <Typography.Text>催促导致转人工</Typography.Text>
                  <Typography.Text type="secondary">
                    {handoffMetrics.urgeManualCount} /{" "}
                    {toPercentText(percent(handoffMetrics.urgeManualCount, handoffMetrics.total))}
                  </Typography.Text>
                </Space>
                <Progress
                  percent={Number(percent(handoffMetrics.urgeManualCount, handoffMetrics.total).toFixed(1))}
                  showInfo={false}
                  strokeColor="#faad14"
                />
              </div>
              <div>
                <Space style={{ width: "100%", justifyContent: "space-between" }}>
                  <Typography.Text>其他原因转人工</Typography.Text>
                  <Typography.Text type="secondary">
                    {handoffMetrics.otherManualCount} /{" "}
                    {toPercentText(percent(handoffMetrics.otherManualCount, handoffMetrics.total))}
                  </Typography.Text>
                </Space>
                <Progress
                  percent={Number(percent(handoffMetrics.otherManualCount, handoffMetrics.total).toFixed(1))}
                  showInfo={false}
                  strokeColor="#722ed1"
                />
              </div>
            </Space>
          ) : (
            <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无转人工数据" />
          )}
        </Card>
      </Card>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} xl={8}>
          <Card title="商机洞察（V1）">
            {latestQualityTaskDetailQuery.isLoading ? (
              <Skeleton active paragraph={{ rows: 4 }} />
            ) : opportunityGroups.length ? (
              <Space direction="vertical" style={{ width: "100%" }} size={12}>
                <Space wrap>
                  <Tag color="blue">总商机 {opportunitySummary.total_count}</Tag>
                  <Tag color="purple">分类数 {opportunitySummary.category_count}</Tag>
                  <Tag color="cyan">来源任务 {toDateTime(latestCompletedQualityTask?.completed_at)}</Tag>
                </Space>
                <Typography.Text type="secondary">{opportunitySummary.summary_text}</Typography.Text>

                <List
                  size="small"
                  dataSource={opportunitySummary.category_breakdown}
                  locale={{ emptyText: "暂无分类摘要" }}
                  renderItem={(item) => (
                    <List.Item key={item.opportunity_type}>
                      <Space wrap>
                        <Tag color={opportunityTypeColors[item.opportunity_type] ?? "default"}>
                          {item.opportunity_name || opportunityTypeLabels[item.opportunity_type] || item.opportunity_type}
                        </Tag>
                        <Tag>商机 {item.count}</Tag>
                        <Tag>会话 {item.session_ids.length}</Tag>
                      </Space>
                    </List.Item>
                  )}
                />

                <Collapse
                  defaultActiveKey={opportunityGroups.length ? [opportunityGroups[0].opportunityType] : []}
                  items={opportunityGroups.map((group) => ({
                    key: group.opportunityType,
                    label: (
                      <Space wrap>
                        <Tag color={opportunityTypeColors[group.opportunityType] ?? "default"}>{group.opportunityName}</Tag>
                        <Tag>商机 {group.items.length}</Tag>
                        <Tag>会话 {group.sessionIds.length}</Tag>
                      </Space>
                    ),
                    children: (
                      <List
                        size="small"
                        dataSource={group.items}
                        renderItem={(item) => (
                          <List.Item key={item.id}>
                            <Space direction="vertical" style={{ width: "100%" }} size={4}>
                              <Space wrap>
                                <Tag>会话 {shortSessionId(item.session_id)}</Tag>
                                <Tag>置信度 {toPercentText(item.confidence * 100, 0)}</Tag>
                                {item.turn_id ? <Tag>轮次 {item.turn_id.slice(0, 8)}</Tag> : null}
                                <Button
                                  type="link"
                                  onClick={() => openConversationDrawer(item.session_id, item.turn_id)}
                                  style={{ paddingInline: 0 }}
                                >
                                  查看会话
                                </Button>
                                <Button
                                  type="link"
                                  onClick={() => {
                                    const query = item.turn_id
                                      ? `?session_id=${encodeURIComponent(item.session_id)}&turn_id=${encodeURIComponent(item.turn_id)}`
                                      : `?session_id=${encodeURIComponent(item.session_id)}`;
                                    navigate(`/conversations${query}`);
                                  }}
                                  style={{ paddingInline: 0 }}
                                >
                                  去会话中心
                                </Button>
                              </Space>
                              <Typography.Text type="secondary">线索：{item.reason}</Typography.Text>
                              <Typography.Text type="secondary">建议动作：{item.suggested_action}</Typography.Text>
                            </Space>
                          </List.Item>
                        )}
                      />
                    ),
                  }))}
                />
              </Space>
            ) : (
              <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂未识别到高置信商机" />
            )}
          </Card>
        </Col>
        <Col xs={24} xl={8}>
          <Card
            title={`待处理未覆盖（聚类 ${openClusters.length} / 系统 ${systemUncovered.total}）`}
            extra={
              <Space size={12}>
                <Typography.Link href="/quality">去质检中心处理</Typography.Link>
                <Typography.Link href="/conversations">去会话中心处理</Typography.Link>
              </Space>
            }
          >
            {clustersQuery.isLoading || conversationsQuery.isLoading ? (
              <Skeleton active paragraph={{ rows: 3 }} />
            ) : (
              <Space direction="vertical" size={12} style={{ width: "100%" }}>
                <Space wrap>
                  <Tag color="blue">咨询未覆盖：{systemUncovered.consultationMissCount}</Tag>
                  <Tag color="orange">服务未覆盖：{systemUncovered.serviceMissCount}</Tag>
                  <Tag color="red">服务未闭环：{systemUncovered.serviceUnresolvedCount}</Tag>
                </Space>

                <Collapse
                  size="small"
                  items={[
                    {
                      key: "quality-cluster",
                      label: `质检未覆盖聚类（${uncoveredClusterTodos.length}）`,
                      children: uncoveredClusterTodos.length ? (
                        <List
                          size="small"
                          dataSource={uncoveredClusterTodos}
                          renderItem={(item) => (
                            <List.Item key={item.id}>
                              <Space direction="vertical" style={{ width: "100%" }} size={2}>
                                <Space wrap>
                                  <Tag color="gold">{item.cluster_type || "未分类"}</Tag>
                                  <Tag>询问次数 {item.ask_count}</Tag>
                                </Space>
                                <Typography.Text type="secondary">
                                  示例问题：{item.sample_questions[0] ?? item.suggested_question}
                                </Typography.Text>
                                <Typography.Text type="secondary">
                                  建议动作：转为草稿并补充标准答案，减少重复兜底。
                                </Typography.Text>
                              </Space>
                            </List.Item>
                          )}
                        />
                      ) : (
                        <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无待处理聚类" />
                      ),
                    },
                    {
                      key: "system-uncovered",
                      label: `系统自发现未覆盖（${systemUncovered.todos.length}）`,
                      children: systemUncovered.todos.length ? (
                        <List
                          size="small"
                          dataSource={systemUncovered.todos}
                          renderItem={(item) => (
                            <List.Item key={`${item.category}-${item.session.id}`}>
                              <Space direction="vertical" style={{ width: "100%" }} size={2}>
                                <Space wrap>
                                  <Tag color={item.category === "consultation_miss" ? "blue" : item.category === "service_miss" ? "orange" : "red"}>
                                    {item.categoryLabel}
                                  </Tag>
                                  <Tag>{sourceLabels[deriveSourceBucket(item.session)]}</Tag>
                                  <Tag>会话 {shortSessionId(item.session.id)}</Tag>
                                </Space>
                                <Typography.Text type="secondary">
                                  用户问题：{item.session.last_user_message || "-"}
                                </Typography.Text>
                                <Typography.Text type="secondary">问题说明：{item.reason}</Typography.Text>
                                <Typography.Text type="secondary">建议动作：{item.suggestion}</Typography.Text>
                                <Space wrap>
                                  <Button
                                    type="link"
                                    style={{ paddingInline: 0 }}
                                    onClick={() => openConversationDrawer(item.session.id)}
                                  >
                                    查看会话
                                  </Button>
                                  <Button
                                    type="link"
                                    style={{ paddingInline: 0 }}
                                    onClick={() => navigate(`/conversations?session_id=${encodeURIComponent(item.session.id)}`)}
                                  >
                                    去会话中心
                                  </Button>
                                </Space>
                              </Space>
                            </List.Item>
                          )}
                        />
                      ) : (
                        <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无系统自发现未覆盖问题" />
                      ),
                    },
                  ]}
                />
              </Space>
            )}
          </Card>
        </Col>
        <Col xs={24} xl={8}>
          <Card title="风险待办">
            {latestQualityTaskDetailQuery.isLoading ? (
              <Skeleton active paragraph={{ rows: 3 }} />
            ) : riskTodoList.length ? (
              <List
                size="small"
                dataSource={riskTodoList}
                renderItem={(item) => (
                  <List.Item key={item.id}>
                    <Space direction="vertical" style={{ width: "100%" }} size={2}>
                      <Space wrap>
                        <Tag color={qualitySeverityColors[item.severity] ?? "default"}>
                          {qualitySeverityLabels[item.severity] ?? item.severity}
                        </Tag>
                        <Tag>{qualityCategoryLabels[item.category] ?? item.category}</Tag>
                        <Tag>最近任务：{toDateTime(latestCompletedQualityTask?.completed_at)}</Tag>
                      </Space>
                      <Typography.Text strong>{item.title}</Typography.Text>
                      <Typography.Text type="secondary">{item.detail}</Typography.Text>
                      <Typography.Text type="secondary">建议动作：{item.suggestion}</Typography.Text>
                    </Space>
                  </List.Item>
                )}
              />
            ) : (
              <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无中高风险待办" />
            )}
          </Card>
        </Col>
      </Row>

      <Card title="运营建议（自动生成）" style={{ marginTop: 16 }}>
        <List
          size="small"
          dataSource={recommendations}
          renderItem={(item) => (
            <List.Item>
              <Typography.Text>{item}</Typography.Text>
            </List.Item>
          )}
        />
      </Card>

      <Card title="预留指标（待外部系统接入）" style={{ marginTop: 16 }}>
        <Space wrap>
          <Tag color="processing">内线电话总量</Tag>
          <Tag color="processing">AI接待电话量</Tag>
          <Tag color="processing">AI接待电话率</Tag>
          <Tag color="processing">AI自助解决电话量</Tag>
          <Tag color="processing">AI节省人力率</Tag>
          <Tag color="processing">AI服务时长</Tag>
          <Tag color="processing">人工服务时长</Tag>
          <Tag color="processing">工单超时量</Tag>
          <Tag color="processing">工单超时率</Tag>
          <Tag color="processing">送物物品TOP</Tag>
          <Tag color="processing">报修物品TOP</Tag>
        </Space>
        <Typography.Paragraph type="secondary" style={{ marginTop: 12, marginBottom: 0 }}>
          这些字段后续可由电话系统、工单系统、BI 或埋点服务直接回传，页面无需改结构即可显示真实指标。
        </Typography.Paragraph>
      </Card>

      <Drawer
        title={`会话详情 · ${shortSessionId(drawerSessionId ?? "")}`}
        placement="right"
        width={760}
        open={Boolean(drawerSessionId)}
        onClose={closeConversationDrawer}
        destroyOnClose
      >
        {conversationDetailQuery.isLoading ? (
          <Skeleton active paragraph={{ rows: 6 }} />
        ) : conversationDetail ? (
          <Space direction="vertical" style={{ width: "100%" }} size={12}>
            <Space wrap>
              <Tag>会话ID {shortSessionId(conversationDetail.id)}</Tag>
              <Tag>{intentTypeLabels[conversationDetail.current_intent_type]}</Tag>
              <Tag>{serviceStateLabels[conversationDetail.dialogue_state] ?? conversationDetail.dialogue_state}</Tag>
              <Tag color="gold">当前意图 {conversationDetail.current_intent || "-"}</Tag>
              <Tag color="blue">轮次 {conversationDetail.turn_count}</Tag>
            </Space>
            {renderConversationTurns(conversationDetail.turns, drawerFocusTurnId)}
          </Space>
        ) : (
          <Empty description="未获取到会话详情" />
        )}
      </Drawer>
    </div>
  );
}
