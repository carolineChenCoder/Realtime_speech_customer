import axios from "axios";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Button,
  Card,
  Col,
  Collapse,
  DatePicker,
  Drawer,
  Empty,
  Form,
  Input,
  Modal,
  Popconfirm,
  Row,
  Select,
  Space,
  Table,
  Tabs,
  Tag,
  Typography,
  message,
} from "antd";
import { useCallback, useEffect, useMemo, useState } from "react";

import { useAuth } from "../features/auth/AuthContext";
import { fetchConversationDetail } from "../services/conversations";
import {
  convertClusterToDraft,
  createQualityTask,
  fetchQualityTaskDetail,
  fetchQualityTasks,
  fetchUncoveredClusters,
} from "../services/quality";
import type {
  ConversationDetailRecord,
  ConversationIntentType,
  ConversationSource,
  KnowledgeEvidenceRecord,
  ServiceDialogueState,
  ConversationTurnRecord,
} from "../types/conversation";
import type {
  QualityFindingRecord,
  QualityTaskPayload,
  QualityTaskRecord,
  SessionAuditRowRecord,
  UncoveredClusterRecord,
} from "../types/quality";

const taskTypeLabels: Record<string, string> = {
  knowledge_audit: "知识质检",
  session_audit: "会话质检",
  uncovered_cluster: "未覆盖聚类",
};

const taskStatusColors: Record<string, string> = {
  pending: "gold",
  running: "processing",
  completed: "green",
  failed: "red",
};

const severityColors: Record<string, string> = {
  high: "red",
  medium: "gold",
  low: "blue",
};

const severityLabels: Record<string, string> = {
  high: "高",
  medium: "中",
  low: "低",
};

const severityRank: Record<string, number> = { high: 0, medium: 1, low: 2 };

const coverageStatusColors: Record<string, string> = {
  open: "gold",
  converted_to_draft: "green",
};

const coverageStatusLabels: Record<string, string> = {
  open: "待转草稿",
  converted_to_draft: "已转草稿",
};

const categoryLabels: Record<string, string> = {
  duplicate_question: "重复问题",
  pending_draft: "待审核草稿",
  short_answer: "答案偏短",
  inactive_knowledge: "失效知识",
  expired_knowledge: "过期知识",
  fallback_session: "兜底会话",
  clarification_overuse: "澄清过多",
  unresolved_service: "服务未闭环",
  document_draft_hit: "命中文档草稿",
  answer_accuracy_risk: "回复准确性风险",
  intent_recognition_risk: "意图识别风险",
  slot_extraction_risk: "槽位提取风险",
  humanization_risk: "人性化表达风险",
  knowledge_gap: "知识覆盖缺口",
  uncovered_cluster: "未覆盖聚类",
};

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

const ragRetrievalModeLabels: Record<string, string> = {
  hybrid_semantic: "混合语义检索",
  local_lexical: "本地词面检索",
  local_fallback: "本地回退检索",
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

const SESSION_ID_REGEX = /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/i;

function getErrorMessage(error: unknown, fallback: string) {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;

    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
  }

  return fallback;
}

function formatDateTime(value?: string | null) {
  if (!value) {
    return "-";
  }

  return new Date(value).toLocaleString("zh-CN", { hour12: false });
}

function formatScore(value: number | null | undefined) {
  if (typeof value !== "number") {
    return "-";
  }
  return `${Math.round(value * 100)}%`;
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

function renderMetricSummary(metrics: Record<string, string | number | boolean | null>) {
  const entries = Object.entries(metrics);

  if (entries.length === 0) {
    return "-";
  }

  return (
    <Space wrap size={[4, 8]}>
      {entries.map(([key, value]) => (
        <Tag key={key}>
          {key}: {String(value)}
        </Tag>
      ))}
    </Space>
  );
}

function normalizeToIsoString(value: unknown): string | null {
  if (value instanceof Date) {
    return value.toISOString();
  }

  if (
    value &&
    typeof value === "object" &&
    "toISOString" in value &&
    typeof (value as { toISOString: () => string }).toISOString === "function"
  ) {
    return (value as { toISOString: () => string }).toISOString();
  }

  if (
    value &&
    typeof value === "object" &&
    "toDate" in value &&
    typeof (value as { toDate: () => Date }).toDate === "function"
  ) {
    return (value as { toDate: () => Date }).toDate().toISOString();
  }

  return null;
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

function extractSessionIdFromFinding(record: QualityFindingRecord): string | null {
  if (record.subject_type === "conversation_session" && record.subject_id) {
    return record.subject_id;
  }

  const candidates = [record.title, record.detail, ...(record.evidence ?? [])].filter(Boolean);
  for (const text of candidates) {
    const matched = String(text).match(SESSION_ID_REGEX);
    if (matched?.[0]) {
      return matched[0];
    }
  }

  return null;
}

function extractTurnIdFromCompositeId(value: string | null | undefined): string | null {
  if (!value) {
    return null;
  }

  const segments = String(value)
    .split(":")
    .map((item) => item.trim())
    .filter(Boolean);
  if (!segments.length) {
    return null;
  }

  const candidate = segments[segments.length - 1];
  return SESSION_ID_REGEX.test(candidate) ? candidate : null;
}

function normalizeComparableText(value: string | null | undefined): string {
  return String(value ?? "")
    .replace(/\s+/g, "")
    .trim();
}

interface QualityTaskFormValues extends QualityTaskPayload {
  session_started_range?: [unknown, unknown] | null;
}

export function QualityPage() {
  const queryClient = useQueryClient();
  const { currentHotel } = useAuth();
  const [messageApi, contextHolder] = message.useMessage();
  const [createOpen, setCreateOpen] = useState(false);
  const [activeTab, setActiveTab] = useState("tasks");
  const [activeTaskId, setActiveTaskId] = useState<string | null>(null);
  const [drawerSessionId, setDrawerSessionId] = useState<string | null>(null);
  const [drawerFocusTurnId, setDrawerFocusTurnId] = useState<string | null>(null);
  const [drawerFocusQuestion, setDrawerFocusQuestion] = useState<string | null>(null);
  const [drawerFocusAssistantReply, setDrawerFocusAssistantReply] = useState<string | null>(null);
  const [taskForm] = Form.useForm();
  const selectedTaskType = Form.useWatch("task_type", taskForm);

  const tasksQuery = useQuery({
    queryKey: ["quality", "tasks", currentHotel?.code],
    queryFn: fetchQualityTasks,
    refetchInterval: (query) => {
      const queryData = query.state.data as { items?: QualityTaskRecord[] } | undefined;
      const items = queryData?.items ?? [];
      return items.some((item) => item.status === "running" || item.status === "pending") ? 1500 : false;
    },
  });

  const taskDetailQuery = useQuery({
    queryKey: ["quality", "task", activeTaskId],
    queryFn: () => fetchQualityTaskDetail(activeTaskId!),
    enabled: Boolean(activeTaskId),
    refetchInterval: (query) => {
      const queryData = query.state.data as { status?: string } | undefined;
      const status = queryData?.status;
      return status === "running" || status === "pending" ? 1500 : false;
    },
  });

  const clustersQuery = useQuery({
    queryKey: ["quality", "clusters", currentHotel?.code],
    queryFn: fetchUncoveredClusters,
  });

  const conversationDetailQuery = useQuery({
    queryKey: ["conversation-detail", drawerSessionId],
    queryFn: () => fetchConversationDetail(drawerSessionId as string),
    enabled: Boolean(drawerSessionId),
  });

  useEffect(() => {
    if (!activeTaskId && tasksQuery.data?.items?.length) {
      setActiveTaskId(tasksQuery.data.items[0].id);
    }
  }, [activeTaskId, tasksQuery.data?.items]);

  const refreshData = async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ["quality"] }),
      queryClient.invalidateQueries({ queryKey: ["drafts"] }),
    ]);
  };

  const turnIdToSessionId = useMemo(() => {
    const mapping = new Map<string, string>();
    const rows = taskDetailQuery.data?.session_audit_rows ?? [];
    rows.forEach((row) => {
      const turnId = extractTurnIdFromCompositeId(row.id);
      if (turnId) {
        mapping.set(turnId, row.session_id);
      }
    });
    return mapping;
  }, [taskDetailQuery.data?.session_audit_rows]);

  const openConversationDrawer = useCallback(
    (
      sessionId: string,
      options?: {
        turnId?: string | null;
        question?: string | null;
        assistantReply?: string | null;
      }
    ) => {
      setDrawerSessionId(sessionId);
      setDrawerFocusTurnId(options?.turnId ?? null);
      setDrawerFocusQuestion(options?.question ?? null);
      setDrawerFocusAssistantReply(options?.assistantReply ?? null);
    },
    []
  );

  const closeConversationDrawer = useCallback(() => {
    setDrawerSessionId(null);
    setDrawerFocusTurnId(null);
    setDrawerFocusQuestion(null);
    setDrawerFocusAssistantReply(null);
  }, []);

  const createTaskMutation = useMutation({
    mutationFn: createQualityTask,
    onSuccess: async (data) => {
      if (data.status === "running" || data.status === "pending") {
        messageApi.success(`${taskTypeLabels[data.task_type]}已创建，正在执行中`);
      } else {
        messageApi.success(`${taskTypeLabels[data.task_type]}已创建并执行完成`);
      }
      setCreateOpen(false);
      setActiveTaskId(data.id);
      setActiveTab("results");
      taskForm.resetFields();
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "创建质检任务失败"));
    },
  });

  const convertClusterMutation = useMutation({
    mutationFn: convertClusterToDraft,
    onSuccess: async (data) => {
      messageApi.success(`已转为知识草稿：${data.draft.question}`);
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "转为知识草稿失败"));
    },
  });

  const taskColumns = useMemo(
    () => [
      { title: "任务名称", dataIndex: "task_name" },
      {
        title: "任务类型",
        dataIndex: "task_type",
        render: (value: string) => taskTypeLabels[value] ?? value,
      },
      {
        title: "状态",
        dataIndex: "status",
        render: (value: string) => <Tag color={taskStatusColors[value] ?? "default"}>{value}</Tag>,
      },
      { title: "问题数", dataIndex: "finding_count" },
      {
        title: "摘要",
        dataIndex: "summary",
        render: (summary: QualityTaskRecord["summary"]) => renderMetricSummary(summary.metrics),
      },
      {
        title: "创建时间",
        dataIndex: "created_at",
        render: (value: string) => formatDateTime(value),
      },
      {
        title: "完成时间",
        dataIndex: "completed_at",
        render: (value: string | null) => formatDateTime(value),
      },
      {
        title: "操作",
        key: "actions",
        render: (_: unknown, record: QualityTaskRecord) => (
          <Button
            type="link"
            onClick={() => {
              setActiveTaskId(record.id);
              setActiveTab("results");
            }}
          >
            查看结果
          </Button>
        ),
      },
    ],
    []
  );

  const findingColumns = useMemo(
    () => [
      {
        title: "级别",
        dataIndex: "severity",
        width: 90,
        render: (value: string) => (
          <Tag color={severityColors[value] ?? "default"}>{severityLabels[value] ?? value}</Tag>
        ),
      },
      {
        title: "会话/对象",
        width: 300,
        render: (_: unknown, record: QualityFindingRecord) => (
          <Space wrap>
            <Tag>{record.subject_type}</Tag>
            {record.subject_id ? <Tag>{record.subject_id}</Tag> : null}
            {record.subject_name ? <Tag>{record.subject_name}</Tag> : null}
          </Space>
        ),
      },
      {
        title: "会话详情",
        width: 120,
        render: (_: unknown, record: QualityFindingRecord) => {
          const turnId =
            record.subject_type === "conversation_turn" && record.subject_id ? record.subject_id : null;
          const sessionId = extractSessionIdFromFinding(record) ?? (turnId ? turnIdToSessionId.get(turnId) ?? null : null);
          if (!sessionId) {
            return "-";
          }

          return (
            <Button type="link" onClick={() => openConversationDrawer(sessionId, { turnId })}>
              查看会话
            </Button>
          );
        },
      },
      { title: "标题", dataIndex: "title", width: 260 },
      { title: "问题说明", dataIndex: "detail", width: 360 },
      { title: "建议动作", dataIndex: "suggestion", width: 320 },
      {
        title: "证据",
        dataIndex: "evidence",
        render: (values: string[]) =>
          values.length ? (
            <Space wrap>
              {values.map((value) => (
                <Tag key={value}>{value}</Tag>
              ))}
            </Space>
          ) : (
            "-"
          ),
      },
    ],
    [openConversationDrawer, turnIdToSessionId]
  );

  const findingGroups = useMemo(() => {
    const findings = taskDetailQuery.data?.findings ?? [];
    const grouped = new Map<string, QualityFindingRecord[]>();

    findings.forEach((item) => {
      const category = item.category || "unknown";
      const list = grouped.get(category) ?? [];
      list.push(item);
      grouped.set(category, list);
    });

    return Array.from(grouped.entries())
      .map(([category, items]) => {
        const highCount = items.filter((item) => item.severity === "high").length;
        const mediumCount = items.filter((item) => item.severity === "medium").length;
        const lowCount = items.filter((item) => item.severity === "low").length;
        const sortedItems = [...items].sort(
          (a, b) => (severityRank[a.severity] ?? 99) - (severityRank[b.severity] ?? 99)
        );
        const objectCount = new Set(items.map((item) => item.subject_id).filter(Boolean)).size;

        return {
          category,
          label: categoryLabels[category] ?? category,
          highCount,
          mediumCount,
          lowCount,
          objectCount,
          items: sortedItems,
        };
      })
      .sort((a, b) => {
        if (b.highCount !== a.highCount) {
          return b.highCount - a.highCount;
        }
        if (b.mediumCount !== a.mediumCount) {
          return b.mediumCount - a.mediumCount;
        }
        return b.items.length - a.items.length;
      });
  }, [taskDetailQuery.data?.findings]);

  const sessionAuditColumns = useMemo(
    () => [
      {
        title: "会话 ID",
        dataIndex: "session_id",
        width: 250,
        render: (value: string, record: SessionAuditRowRecord) => (
          <Space>
            <Tag>{shortSessionId(value)}</Tag>
            <Button
              type="link"
              onClick={() =>
                openConversationDrawer(value, {
                  turnId: extractTurnIdFromCompositeId(record.id),
                  question: record.question,
                  assistantReply: record.assistant_reply,
                })
              }
            >
              查看会话
            </Button>
          </Space>
        ),
      },
      { title: "问题", dataIndex: "question", width: 260 },
      { title: "机器人回复", dataIndex: "assistant_reply", width: 320 },
      { title: "识别意图", dataIndex: "recognized_intent", width: 180 },
      {
        title: "意图是否正确",
        dataIndex: "intent_is_correct",
        width: 130,
        render: (value: boolean) => <Tag color={value ? "green" : "red"}>{value ? "正确" : "错误"}</Tag>,
      },
      {
        title: "提取槽位",
        dataIndex: "extracted_slots",
        width: 260,
        render: (values: Record<string, unknown>) => {
          const entries = Object.entries(values ?? {});
          if (!entries.length) {
            return "-";
          }

          return (
            <Space wrap>
              {entries.map(([key, value]) => (
                <Tag key={key}>
                  {key}: {String(value)}
                </Tag>
              ))}
            </Space>
          );
        },
      },
      {
        title: "槽位是否正确",
        dataIndex: "slot_is_correct",
        width: 130,
        render: (value: boolean | null) =>
          value === null ? "-" : <Tag color={value ? "green" : "red"}>{value ? "正确" : "错误"}</Tag>,
      },
      {
        title: "向量召回知识",
        dataIndex: "vector_retrieval_knowledge",
        width: 240,
        render: (values: string[]) =>
          values.length ? (
            <Space wrap>
              {values.map((value) => (
                <Tag key={value}>{value}</Tag>
              ))}
            </Space>
          ) : (
            "-"
          ),
      },
      {
        title: "向量召回是否正确",
        dataIndex: "vector_retrieval_is_correct",
        width: 150,
        render: (value: boolean | null) =>
          value === null ? "-" : <Tag color={value ? "green" : "red"}>{value ? "正确" : "错误"}</Tag>,
      },
      {
        title: "根因分析",
        dataIndex: "root_cause_analysis",
        width: 320,
      },
    ],
    [openConversationDrawer]
  );

  const clusterColumns = useMemo(
    () => [
      { title: "问题类型", dataIndex: "cluster_type", width: 180 },
      { title: "询问次数", dataIndex: "ask_count", width: 100 },
      {
        title: "覆盖状态",
        dataIndex: "coverage_status",
        width: 120,
        render: (value: string) => (
          <Tag color={coverageStatusColors[value] ?? "default"}>{coverageStatusLabels[value] ?? value}</Tag>
        ),
      },
      {
        title: "询问问题",
        dataIndex: "sample_questions",
        width: 320,
        render: (values: string[]) => (
          <Space wrap>
            {values.map((value) => (
              <Tag key={value}>{value}</Tag>
            ))}
          </Space>
        ),
      },
      {
        title: "建议问题",
        dataIndex: "suggested_question",
        width: 280,
      },
      {
        title: "建议答案",
        dataIndex: "suggested_answer",
        width: 360,
      },
      {
        title: "会话 ID",
        dataIndex: "session_ids",
        width: 260,
        render: (values: string[]) => (
          <Space wrap>
            {values.slice(0, 3).map((value) => (
              <Tag key={value}>{value.slice(0, 8)}</Tag>
            ))}
            {values.length > 3 ? <Tag>+{values.length - 3}</Tag> : null}
          </Space>
        ),
      },
      {
        title: "操作",
        key: "actions",
        width: 120,
        render: (_: unknown, record: UncoveredClusterRecord) =>
          record.coverage_status === "converted_to_draft" ? (
            <Tag color="green">已生成草稿</Tag>
          ) : (
            <Popconfirm title="确认转为知识草稿？" onConfirm={() => convertClusterMutation.mutate(record.id)}>
              <Button type="link" loading={convertClusterMutation.isPending}>
                转为草稿
              </Button>
            </Popconfirm>
          ),
      },
    ],
    [convertClusterMutation]
  );

  const taskStats = useMemo(() => {
    const items = tasksQuery.data?.items ?? [];
    const clusterItems = clustersQuery.data?.items ?? [];

    return {
      taskTotal: items.length,
      completedTasks: items.filter((item) => item.status === "completed").length,
      openClusters: clusterItems.filter((item) => item.coverage_status === "open").length,
      convertedClusters: clusterItems.filter((item) => item.coverage_status === "converted_to_draft").length,
    };
  }, [clustersQuery.data?.items, tasksQuery.data?.items]);

  const conversationDetail = conversationDetailQuery.data as ConversationDetailRecord | undefined;
  const resolvedDrawerFocusTurnId = useMemo(() => {
    if (!conversationDetail) {
      return drawerFocusTurnId;
    }

    if (drawerFocusTurnId && conversationDetail.turns.some((turn) => turn.id === drawerFocusTurnId)) {
      return drawerFocusTurnId;
    }

    const normalizedQuestion = normalizeComparableText(drawerFocusQuestion);
    const normalizedAssistantReply = normalizeComparableText(drawerFocusAssistantReply);
    if (!normalizedQuestion && !normalizedAssistantReply) {
      return null;
    }

    const matchedTurn = conversationDetail.turns.find((turn) => {
      const questionMatched = normalizedQuestion
        ? normalizeComparableText(turn.user_message) === normalizedQuestion
        : true;
      const assistantMatched = normalizedAssistantReply
        ? normalizeComparableText(turn.assistant_message) === normalizedAssistantReply
        : true;
      return questionMatched && assistantMatched;
    });
    return matchedTurn?.id ?? null;
  }, [conversationDetail, drawerFocusAssistantReply, drawerFocusQuestion, drawerFocusTurnId]);

  useEffect(() => {
    if (!resolvedDrawerFocusTurnId) {
      return;
    }

    const timer = window.setTimeout(() => {
      const element = document.getElementById(`quality-turn-${resolvedDrawerFocusTurnId}`);
      element?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 80);

    return () => window.clearTimeout(timer);
  }, [resolvedDrawerFocusTurnId, drawerSessionId]);

  const renderGroupedFindings = () =>
    findingGroups.length ? (
      <Collapse
        defaultActiveKey={findingGroups.length ? [findingGroups[0].category] : []}
        items={findingGroups.map((group) => ({
          key: group.category,
          label: (
            <Space wrap>
              <Typography.Text strong>{group.label}</Typography.Text>
              <Tag>问题 {group.items.length}</Tag>
              <Tag color="red">高 {group.highCount}</Tag>
              <Tag color="gold">中 {group.mediumCount}</Tag>
              <Tag color="blue">低 {group.lowCount}</Tag>
              <Tag>对象 {group.objectCount}</Tag>
            </Space>
          ),
          children: (
            <Table
              rowKey="id"
              dataSource={group.items}
              columns={findingColumns}
              pagination={{ pageSize: 5 }}
              scroll={{ x: 1750 }}
              locale={{ emptyText: "当前类型暂无问题" }}
            />
          ),
        }))}
      />
    ) : (
      <Empty description="当前任务暂无问题" />
    );

  const renderConversationTurns = (turns: ConversationTurnRecord[], focusTurnId?: string | null) => {
    if (!turns.length) {
      return <Empty description="该会话暂无轮次数据" />;
    }

    return (
      <div
        style={{
          minHeight: 280,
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
                    {turn.slot_prompt_source ? <Tag>提问来源: {turn.slot_prompt_source}</Tag> : null}
                    {turn.slot_prompt_type ? <Tag>提问类型: {turn.slot_prompt_type}</Tag> : null}
                    {turn.slot_prompt_slot_key ? <Tag>目标槽位: {turn.slot_prompt_slot_key}</Tag> : null}
                    {turn.clarification_reason ? <Tag color="orange">澄清原因: {turn.clarification_reason}</Tag> : null}
                  </Space>
                  <Typography.Text type="secondary">已提取槽位</Typography.Text>
                  <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>{formatStructuredValue(turn.slot_values)}</pre>
                  <Typography.Text type="secondary">缺失槽位</Typography.Text>
                  <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>{formatStructuredValue(turn.missing_slots)}</pre>
                  {turn.simulated_action ? (
                    <>
                      <Typography.Text type="secondary">模拟动作</Typography.Text>
                      <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
                        {formatStructuredValue(turn.simulated_action)}
                      </pre>
                    </>
                  ) : null}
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
              id={`quality-turn-${turn.id}`}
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
                  <div style={{ marginTop: 6 }}>
                    <Typography.Text style={{ fontSize: 12, color: "#dbeafe", display: "inline-flex", gap: 6 }}>
                      {isFocused ? <Tag color="gold" style={{ marginInlineEnd: 0 }}>本轮</Tag> : null}
                      用户 · {formatDateTime(turn.created_at)}
                    </Typography.Text>
                  </div>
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
                  <div style={{ marginTop: 6 }}>
                    <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                      {isFocused ? <Tag color="gold" style={{ marginInlineEnd: 6 }}>本轮</Tag> : null}
                      AI · {formatDateTime(turn.created_at)}
                    </Typography.Text>
                  </div>
                  <Collapse
                    size="small"
                    style={{ marginTop: 10, background: "transparent" }}
                    items={analysisPanelItems}
                  />
                </div>
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div>
      {contextHolder}
      <Space direction="vertical" size={16} style={{ width: "100%" }}>
        <Space align="start" style={{ width: "100%", justifyContent: "space-between" }}>
          <div>
            <Typography.Title level={2}>质检中心</Typography.Title>
            <Typography.Paragraph type="secondary" style={{ marginBottom: 0 }}>
              支持知识质检、会话质检和未覆盖问题聚类，并可直接转为知识草稿。
            </Typography.Paragraph>
          </div>
          <Button type="primary" onClick={() => setCreateOpen(true)}>
            创建质检任务
          </Button>
        </Space>

        <Row gutter={[16, 16]}>
          <Col xs={24} md={6}>
            <Card>
              <Typography.Text type="secondary">任务总数</Typography.Text>
              <Typography.Title level={3} style={{ marginTop: 8, marginBottom: 0 }}>
                {taskStats.taskTotal}
              </Typography.Title>
            </Card>
          </Col>
          <Col xs={24} md={6}>
            <Card>
              <Typography.Text type="secondary">已完成任务</Typography.Text>
              <Typography.Title level={3} style={{ marginTop: 8, marginBottom: 0 }}>
                {taskStats.completedTasks}
              </Typography.Title>
            </Card>
          </Col>
          <Col xs={24} md={6}>
            <Card>
              <Typography.Text type="secondary">待补知识聚类</Typography.Text>
              <Typography.Title level={3} style={{ marginTop: 8, marginBottom: 0 }}>
                {taskStats.openClusters}
              </Typography.Title>
            </Card>
          </Col>
          <Col xs={24} md={6}>
            <Card>
              <Typography.Text type="secondary">已转草稿聚类</Typography.Text>
              <Typography.Title level={3} style={{ marginTop: 8, marginBottom: 0 }}>
                {taskStats.convertedClusters}
              </Typography.Title>
            </Card>
          </Col>
        </Row>

        <Tabs
          activeKey={activeTab}
          onChange={setActiveTab}
          items={[
            {
              key: "tasks",
              label: "质检任务",
              children: (
                <Card>
                  <Table
                    rowKey="id"
                    loading={tasksQuery.isLoading}
                    dataSource={tasksQuery.data?.items ?? []}
                    columns={taskColumns}
                    pagination={false}
                    scroll={{ x: 1200 }}
                  />
                </Card>
              ),
            },
            {
              key: "results",
              label: "任务结果",
              children: activeTaskId ? (
                <Space direction="vertical" size={16} style={{ width: "100%" }}>
                  <Card loading={taskDetailQuery.isLoading}>
                    {taskDetailQuery.data ? (
                      <Space direction="vertical" size={12} style={{ width: "100%" }}>
                        <Space wrap>
                          <Tag color="blue">
                            {taskTypeLabels[taskDetailQuery.data.task_type] ?? taskDetailQuery.data.task_type}
                          </Tag>
                          <Tag color={taskStatusColors[taskDetailQuery.data.status] ?? "default"}>
                            {taskDetailQuery.data.status}
                          </Tag>
                        </Space>
                        <Typography.Title level={4} style={{ margin: 0 }}>
                          {taskDetailQuery.data.task_name}
                        </Typography.Title>
                        <Space wrap>
                          <Tag>高风险 {taskDetailQuery.data.summary.high_severity_count}</Tag>
                          <Tag>中风险 {taskDetailQuery.data.summary.medium_severity_count}</Tag>
                          <Tag>低风险 {taskDetailQuery.data.summary.low_severity_count}</Tag>
                          <Tag>总问题 {taskDetailQuery.data.summary.total_findings}</Tag>
                          {taskDetailQuery.data.session_started_from ? (
                            <Tag>会话起始 ≥ {formatDateTime(taskDetailQuery.data.session_started_from)}</Tag>
                          ) : null}
                          {taskDetailQuery.data.session_started_to ? (
                            <Tag>会话起始 ≤ {formatDateTime(taskDetailQuery.data.session_started_to)}</Tag>
                          ) : null}
                        </Space>
                        <div>{renderMetricSummary(taskDetailQuery.data.summary.metrics)}</div>
                      </Space>
                    ) : (
                      <Empty description="暂无任务详情" />
                    )}
                  </Card>

                  {taskDetailQuery.data?.task_type === "session_audit" ? (
                    <Card>
                      <Tabs
                        defaultActiveKey="session_rows"
                        items={[
                          {
                            key: "session_rows",
                            label: `会话明细 (${taskDetailQuery.data?.session_audit_rows?.length ?? 0})`,
                            children: (
                              <Table<SessionAuditRowRecord>
                                rowKey="id"
                                dataSource={taskDetailQuery.data?.session_audit_rows ?? []}
                                columns={sessionAuditColumns}
                                pagination={{ pageSize: 5 }}
                                scroll={{ x: 2200 }}
                                locale={{ emptyText: "当前任务暂无会话质检明细" }}
                              />
                            ),
                          },
                          {
                            key: "findings",
                            label: `风险问题 (${taskDetailQuery.data?.findings?.length ?? 0})`,
                            children: renderGroupedFindings(),
                          },
                        ]}
                      />
                    </Card>
                  ) : (
                    <Card>{renderGroupedFindings()}</Card>
                  )}
                </Space>
              ) : (
                <Card>
                  <Empty description="请先选择一个质检任务" />
                </Card>
              ),
            },
            {
              key: "clusters",
              label: "未覆盖聚类",
              children: (
                <Card>
                  <Table
                    rowKey="id"
                    loading={clustersQuery.isLoading}
                    dataSource={clustersQuery.data?.items ?? []}
                    columns={clusterColumns}
                    pagination={{ pageSize: 5 }}
                    scroll={{ x: 1500 }}
                  />
                </Card>
              ),
            },
          ]}
        />
      </Space>

      <Drawer
        title="会话详情"
        open={Boolean(drawerSessionId)}
        placement="right"
        width={720}
        onClose={closeConversationDrawer}
      >
        {conversationDetailQuery.isLoading ? (
          <Typography.Text>会话详情加载中...</Typography.Text>
        ) : conversationDetailQuery.isError ? (
          <Empty description={getErrorMessage(conversationDetailQuery.error, "会话详情加载失败")} />
        ) : conversationDetail ? (
          <Space direction="vertical" size={12} style={{ width: "100%" }}>
            <Space wrap>
              <Tag color="blue">{shortSessionId(conversationDetail.id)}</Tag>
              <Tag>{intentTypeLabels[conversationDetail.current_intent_type]}</Tag>
              <Tag color="gold">{sourceLabels[conversationDetail.last_source]}</Tag>
              <Tag>主意图：{conversationDetail.current_intent}</Tag>
              <Tag>轮次：{conversationDetail.turn_count}</Tag>
            </Space>

            <Typography.Text type="secondary">当前槽位</Typography.Text>
            <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
              {formatStructuredValue(conversationDetail.slot_values)}
            </pre>

            <Typography.Text type="secondary">用户与 AI 对话</Typography.Text>
            {renderConversationTurns(conversationDetail.turns, resolvedDrawerFocusTurnId)}
          </Space>
        ) : (
          <Empty description="暂无会话详情" />
        )}
      </Drawer>

      <Modal
        title="创建质检任务"
        open={createOpen}
        onCancel={() => {
          setCreateOpen(false);
          taskForm.resetFields();
        }}
        onOk={() => taskForm.submit()}
        confirmLoading={createTaskMutation.isPending}
      >
        <Form
          form={taskForm}
          layout="vertical"
          initialValues={{ task_type: "knowledge_audit" }}
          onFinish={(values: QualityTaskFormValues) => {
            const [rangeStart, rangeEnd] = values.session_started_range ?? [];
            const payload: QualityTaskPayload = {
              task_type: values.task_type,
              task_name: values.task_name,
              scope_note: values.scope_note,
              run_async: true,
            };

            if (values.task_type === "session_audit") {
              payload.session_started_from = normalizeToIsoString(rangeStart);
              payload.session_started_to = normalizeToIsoString(rangeEnd);
            }

            createTaskMutation.mutate(payload);
          }}
        >
          <Form.Item
            label="任务类型"
            name="task_type"
            rules={[{ required: true, message: "请选择任务类型" }]}
            tooltip="知识质检：检查知识库质量；会话质检：逐会话校验意图/槽位/回复；未覆盖聚类：发现高频未命中问题。"
          >
            <Select
              options={[
                { label: "知识质检", value: "knowledge_audit" },
                { label: "会话质检", value: "session_audit" },
                { label: "未覆盖聚类", value: "uncovered_cluster" },
              ]}
            />
          </Form.Item>
          <Form.Item label="任务名称" name="task_name" tooltip="不填时系统会按任务类型和时间自动生成名称。">
            <Input placeholder="不填则自动生成任务名称" />
          </Form.Item>
          <Form.Item label="任务备注" name="scope_note" tooltip="用于记录本次任务范围、目标或批次说明。">
            <Input.TextArea rows={3} placeholder="可选，用于标记本次质检范围" />
          </Form.Item>
          {selectedTaskType === "session_audit" ? (
            <Form.Item
              label="会话时间范围"
              name="session_started_range"
              tooltip="仅质检该时间段内开始的会话。留空则默认全量会话。"
            >
              <DatePicker.RangePicker
                showTime
                style={{ width: "100%" }}
                placeholder={["会话开始时间（起）", "会话开始时间（止）"]}
              />
            </Form.Item>
          ) : null}
        </Form>
      </Modal>
    </div>
  );
}
