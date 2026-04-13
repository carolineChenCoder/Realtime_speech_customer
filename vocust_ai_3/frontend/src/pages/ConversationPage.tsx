import { EyeOutlined } from "@ant-design/icons";
import { useQuery } from "@tanstack/react-query";
import { Button, Card, Collapse, Drawer, Empty, Input, Space, Table, Tag, Tooltip, Typography } from "antd";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";

import { fetchConversationDetail, fetchConversations } from "../services/conversations";
import { buildRouteTraceLinesFromTurn } from "../utils/conversationTrace";
import type {
  ConversationDetailRecord,
  ConversationIntentType,
  KnowledgeEvidenceRecord,
  ConversationSessionRecord,
  ConversationSource,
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

const ragRetrievalModeLabels: Record<string, string> = {
  hybrid_semantic: "混合语义检索",
  local_lexical: "本地词面检索",
  local_fallback: "本地回退检索",
};

function formatDateTime(value?: string) {
  if (!value) {
    return "-";
  }

  return new Date(value).toLocaleString("zh-CN", { hour12: false });
}

function formatScore(value?: number | null) {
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

function formatStructuredValue(value: unknown) {
  if (value === null || value === undefined) {
    return "-";
  }

  if (Array.isArray(value)) {
    if (value.length === 0) {
      return "-";
    }
    return JSON.stringify(value, null, 2);
  }

  if (typeof value === "object") {
    if (Object.keys(value as Record<string, unknown>).length === 0) {
      return "-";
    }
    return JSON.stringify(value, null, 2);
  }

  return String(value);
}

function renderMessagePreview(value: string | null | undefined) {
  const text = (value ?? "").trim();
  if (!text) {
    return "-";
  }

  return (
    <Tooltip title={text} placement="topLeft">
      <Typography.Text
        style={{
          display: "inline-block",
          maxWidth: "100%",
          overflow: "hidden",
          whiteSpace: "nowrap",
          textOverflow: "ellipsis",
          verticalAlign: "bottom",
        }}
      >
        {text}
      </Typography.Text>
    </Tooltip>
  );
}

function renderQueuedIntentSummary(items: ConversationSessionRecord["queued_intents"]) {
  if (!items.length) {
    return "-";
  }

  return (
    <Space wrap>
      {items.map((item) => (
        <Tag key={item.intent_id}>
          {item.intent_name}
          {item.missing_slots.length ? ` · 待补 ${item.missing_slots.join("、")}` : " · 待确认"}
        </Tag>
      ))}
    </Space>
  );
}

export function ConversationPage() {
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [searchParams] = useSearchParams();
  const presetSessionId = searchParams.get("session_id");
  const presetTurnId = searchParams.get("turn_id");
  const presetSearch = (searchParams.get("search") ?? "").trim();
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [searchInput, setSearchInput] = useState(presetSearch);
  const [searchKeyword, setSearchKeyword] = useState(presetSearch);

  const conversationsQuery = useQuery({
    queryKey: ["conversations", page, pageSize, searchKeyword],
    queryFn: () =>
      fetchConversations({
        page,
        page_size: pageSize,
        search: searchKeyword || undefined,
      }),
  });

  const detailQuery = useQuery({
    queryKey: ["conversation-detail", selectedSessionId],
    queryFn: () => fetchConversationDetail(selectedSessionId as string),
    enabled: Boolean(selectedSessionId),
  });

  useEffect(() => {
    if (presetSessionId) {
      setSelectedSessionId(presetSessionId);
    }
  }, [presetSessionId]);

  useEffect(() => {
    setSearchInput(presetSearch);
    setSearchKeyword(presetSearch);
    setPage(1);
  }, [presetSearch]);

  const sessionColumns = useMemo(
    () => [
      {
        title: "会话 ID",
        dataIndex: "id",
        width: 180,
        render: (value: string) => (
          <Typography.Text copyable={{ text: value }}>{value.slice(0, 8)}...</Typography.Text>
        ),
      },
      {
        title: "意图类型",
        dataIndex: "current_intent_type",
        width: 120,
        render: (value: ConversationIntentType) => (
          <Tag color={value === "service" ? "purple" : value === "consultation" ? "blue" : "default"}>
            {intentTypeLabels[value]}
          </Tag>
        ),
      },
      { title: "主意图", dataIndex: "current_intent", width: 180 },
      {
        title: "命中来源",
        dataIndex: "last_source",
        width: 130,
        render: (value: ConversationSource) => <Tag color="gold">{sourceLabels[value]}</Tag>,
      },
      {
        title: "服务状态",
        dataIndex: "dialogue_state",
        width: 110,
        render: (value: ServiceDialogueState) => serviceStateLabels[value],
      },
      {
        title: "排队意图",
        dataIndex: "queued_intents",
        width: 220,
        render: (value: ConversationSessionRecord["queued_intents"]) => renderQueuedIntentSummary(value),
      },
      { title: "轮次数", dataIndex: "turn_count", width: 90 },
      {
        title: "最近问题",
        dataIndex: "last_user_message",
        width: 280,
        render: (value: string | null) => renderMessagePreview(value),
      },
      {
        title: "最近回复",
        dataIndex: "last_assistant_message",
        width: 300,
        render: (value: string | null) => renderMessagePreview(value),
      },
      {
        title: "更新时间",
        dataIndex: "updated_at",
        width: 170,
        render: (value: string) => formatDateTime(value),
      },
      {
        title: "操作",
        key: "actions",
        width: 110,
        fixed: "right" as const,
        render: (_: unknown, record: ConversationSessionRecord) => (
          <Button type="link" icon={<EyeOutlined />} onClick={() => setSelectedSessionId(record.id)}>
            查看详情
          </Button>
        ),
      },
    ],
    []
  );

  const activeSession = detailQuery.data as ConversationDetailRecord | undefined;
  useEffect(() => {
    if (!presetTurnId || !presetSessionId || selectedSessionId !== presetSessionId || !detailQuery.data) {
      return;
    }

    const timer = window.setTimeout(() => {
      const element = document.getElementById(`conversation-turn-${presetTurnId}`);
      element?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 80);

    return () => window.clearTimeout(timer);
  }, [detailQuery.data, presetSessionId, presetTurnId, selectedSessionId]);

  const renderConversationTurns = () => {
    const turns = activeSession?.turns ?? [];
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
          const isFocused = Boolean(presetTurnId) && turn.id === presetTurnId;
          const knowledgeEvidences = turn.knowledge_evidences ?? [];
          const routeTraceLines = buildRouteTraceLinesFromTurn(turn);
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
            {
              key: "route-trace",
              label: "详细链路",
              children: routeTraceLines.length ? (
                <Space direction="vertical" size={6} style={{ width: "100%" }}>
                  {routeTraceLines.map((line, index) => (
                    <Typography.Text key={`${turn.id}-trace-${index}`}>
                      {index + 1}. {line}
                    </Typography.Text>
                  ))}
                </Space>
              ) : (
                <Typography.Text type="secondary">当前轮次没有可展示的链路信息。</Typography.Text>
              ),
            },
          ];

          return (
            <div
              id={`conversation-turn-${turn.id}`}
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
                    <Typography.Text style={{ fontSize: 12, color: "#dbeafe" }}>
                      {isFocused ? <Tag color="gold" style={{ marginInlineEnd: 6 }}>本轮</Tag> : null}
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

  const handleSearch = () => {
    setPage(1);
    setSearchKeyword(searchInput.trim());
  };

  const handleResetSearch = () => {
    setPage(1);
    setSearchInput("");
    setSearchKeyword("");
  };

  return (
    <div>
      <Typography.Title level={2}>会话中心</Typography.Title>
      <Typography.Paragraph type="secondary">
        当前展示文本测试生成的咨询类和服务类会话记录，可查看命中来源、服务状态、槽位收集结果和模拟动作。
      </Typography.Paragraph>
      <Card>
        <Space style={{ width: "100%", justifyContent: "space-between", marginBottom: 12 }} wrap>
          <Input.Search
            allowClear
            enterButton="搜索"
            placeholder="搜索会话ID、主意图、最近问题、最近回复"
            style={{ width: 420, maxWidth: "100%" }}
            value={searchInput}
            onChange={(event) => setSearchInput(event.target.value)}
            onSearch={handleSearch}
          />
          <Space>
            <Button onClick={handleResetSearch}>重置</Button>
            <Tag color="blue">总会话：{conversationsQuery.data?.total ?? 0}</Tag>
          </Space>
        </Space>
        <Table<ConversationSessionRecord>
          rowKey="id"
          loading={conversationsQuery.isLoading}
          dataSource={conversationsQuery.data?.items ?? []}
          columns={sessionColumns}
          scroll={{ x: 1800 }}
          pagination={{
            current: conversationsQuery.data?.page ?? page,
            pageSize: conversationsQuery.data?.page_size ?? pageSize,
            total: conversationsQuery.data?.total ?? 0,
            showSizeChanger: true,
            showTotal: (total, range) => `第 ${range[0]}-${range[1]} 条 / 共 ${total} 条`,
            onChange: (nextPage, nextPageSize) => {
              if (nextPageSize !== pageSize) {
                setPageSize(nextPageSize);
                setPage(1);
                return;
              }
              setPage(nextPage);
            },
          }}
        />
      </Card>

      <Drawer
        title="会话详情"
        open={Boolean(selectedSessionId)}
        placement="right"
        width={720}
        onClose={() => setSelectedSessionId(null)}
      >
        {detailQuery.isLoading ? (
          <Typography.Text>会话详情加载中...</Typography.Text>
        ) : detailQuery.isError ? (
          <Empty description="会话详情加载失败" />
        ) : activeSession ? (
          <Space direction="vertical" size={12} style={{ width: "100%" }}>
            <Space wrap>
              <Tag color="blue">{activeSession.id.slice(0, 8)}...</Tag>
              <Tag>{intentTypeLabels[activeSession.current_intent_type]}</Tag>
              <Tag color="gold">{sourceLabels[activeSession.last_source]}</Tag>
              <Tag>主意图：{activeSession.current_intent}</Tag>
              <Tag>轮次：{activeSession.turn_count}</Tag>
            </Space>

            <Typography.Text type="secondary">当前槽位</Typography.Text>
            <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>{formatStructuredValue(activeSession.slot_values)}</pre>

            <Typography.Text type="secondary">缺失槽位</Typography.Text>
            <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
              {formatStructuredValue(activeSession.missing_slots)}
            </pre>

            <Typography.Text type="secondary">排队意图</Typography.Text>
            <div>{renderQueuedIntentSummary(activeSession.queued_intents)}</div>

            <Typography.Text type="secondary">用户与 AI 对话</Typography.Text>
            {renderConversationTurns()}
          </Space>
        ) : (
          <Empty description="暂无会话详情" />
        )}
      </Drawer>
    </div>
  );
}
