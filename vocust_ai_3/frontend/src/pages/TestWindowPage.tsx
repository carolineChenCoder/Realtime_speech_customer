import { LoadingOutlined, ReloadOutlined, SendOutlined } from "@ant-design/icons";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Button, Card, Col, Collapse, Input, Row, Space, Tag, Typography, message } from "antd";
import axios from "axios";
import { useEffect, useRef, useState } from "react";

import { sendTestMessage } from "../services/conversations";
import { buildRouteTraceLinesFromDebug } from "../utils/conversationTrace";
import type {
  ConversationDebugInfo,
  ConversationIntentType,
  ConversationSource,
  ServiceDialogueState,
} from "../types/conversation";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  debug?: ConversationDebugInfo;
  pending?: boolean;
  streaming?: boolean;
}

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

const WAITING_REPLY_TEMPLATES: Array<{ first: string; second: string }> = [
  {
    first: "收到，我先帮您核对一下。",
    second: "我正在检索最匹配的信息，请稍等片刻。",
  },
  {
    first: "明白了，这条我来查。",
    second: "我会尽快给您一个准确回复。",
  },
  {
    first: "好的，我先处理这条请求。",
    second: "正在对照知识和配置，请稍候。",
  },
  {
    first: "我来帮您确认细节。",
    second: "正在快速整理答案，马上返回。",
  },
  {
    first: "已收到您的问题。",
    second: "我正在检索相关信息，很快回复您。",
  },
  {
    first: "收到，这条我马上跟进。",
    second: "先帮您查一下，稍后给到结果。",
  },
];

function hashText(value: string) {
  let hash = 0;
  for (let index = 0; index < value.length; index += 1) {
    hash = (hash * 31 + value.charCodeAt(index)) >>> 0;
  }
  return hash;
}

function pickWaitingReply(seedText: string, messageCount: number) {
  const seed = `${seedText}-${messageCount}-${Date.now()}`;
  const index = hashText(seed) % WAITING_REPLY_TEMPLATES.length;
  return WAITING_REPLY_TEMPLATES[index];
}

function getErrorMessage(error: unknown, fallback: string) {
  if (axios.isAxiosError(error)) {
    const detail = error.response?.data?.detail;

    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
  }

  return fallback;
}

function formatPercent(value?: number) {
  if (typeof value !== "number") {
    return "-";
  }

  return `${Math.round(value * 100)}%`;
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

function formatDateTime(value?: string) {
  if (!value) {
    return "-";
  }

  return new Date(value).toLocaleString("zh-CN", { hour12: false });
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

function renderQueuedIntentSummary(items: ConversationDebugInfo["queued_intents"]) {
  if (!items.length) {
    return "-";
  }

  return items
    .map((item) =>
      item.missing_slots.length
        ? `${item.intent_name}（待补：${item.missing_slots.join("、")}）`
        : `${item.intent_name}（待确认）`
    )
    .join("；");
}

export function TestWindowPage() {
  const queryClient = useQueryClient();
  const [messageApi, contextHolder] = message.useMessage();
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [inputValue, setInputValue] = useState("");
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [latestDebug, setLatestDebug] = useState<ConversationDebugInfo | null>(null);
  const [turnCount, setTurnCount] = useState(0);
  const timerIdsRef = useRef<number[]>([]);

  const trackTimer = (timerId: number) => {
    timerIdsRef.current.push(timerId);
  };

  const clearTrackedTimers = () => {
    timerIdsRef.current.forEach((timerId) => window.clearTimeout(timerId));
    timerIdsRef.current = [];
  };

  const streamAssistantMessage = (
    messageId: string,
    fullMessage: string,
    createdAt: string,
    debug: ConversationDebugInfo
  ) => {
    const target = fullMessage || "";
    if (!target.length) {
      setChatMessages((previous) =>
        previous.map((messageItem) =>
          messageItem.id === messageId
            ? {
                ...messageItem,
                content: target,
                createdAt,
                pending: false,
                streaming: false,
                debug,
              }
            : messageItem
        )
      );
      return;
    }

    let cursor = 0;
    const tick = () => {
      const remaining = target.length - cursor;
      const step = Math.max(1, Math.min(4, Math.ceil(remaining / 14)));
      cursor = Math.min(target.length, cursor + step);
      const done = cursor >= target.length;
      const nextContent = target.slice(0, cursor);

      setChatMessages((previous) =>
        previous.map((messageItem) =>
          messageItem.id === messageId
            ? {
                ...messageItem,
                content: nextContent,
                createdAt,
                pending: false,
                streaming: !done,
                debug: done ? debug : undefined,
              }
            : messageItem
        )
      );

      if (!done) {
        const timerId = window.setTimeout(tick, 24);
        trackTimer(timerId);
      }
    };

    tick();
  };

  useEffect(() => {
    return () => {
      clearTrackedTimers();
    };
  }, []);

  const sendMutation = useMutation({
    mutationFn: sendTestMessage,
  });

  const handleSend = () => {
    const userMessage = inputValue.trim();

    if (!userMessage) {
      messageApi.warning("请输入测试内容");
      return;
    }

    if (sendMutation.isPending) {
      messageApi.info("上一条消息仍在处理中，请稍候再发送");
      return;
    }

    const requestId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const pendingUserId = `pending-user-${requestId}`;
    const pendingAssistantId = `pending-assistant-${requestId}`;
    const now = new Date().toISOString();
    const waitingReply = pickWaitingReply(userMessage, chatMessages.length);

    setChatMessages((previous) => [
      ...previous,
      {
        id: pendingUserId,
        role: "user",
        content: userMessage,
        createdAt: now,
      },
      {
        id: pendingAssistantId,
        role: "assistant",
        content: waitingReply.first,
        createdAt: now,
        pending: true,
      },
    ]);
    setInputValue("");

    const waitingSecondSentenceTimer = window.setTimeout(() => {
      setChatMessages((previous) =>
        previous.map((messageItem) =>
          messageItem.id === pendingAssistantId && messageItem.pending
            ? {
                ...messageItem,
                content: `${waitingReply.first}\n${waitingReply.second}`,
              }
            : messageItem
        )
      );
    }, 700);
    trackTimer(waitingSecondSentenceTimer);

    sendMutation.mutate({
      session_id: sessionId,
      user_message: userMessage,
    }, {
      onSuccess: async (data) => {
        setSessionId(data.session.id);
        setLatestDebug(data.debug);
        setTurnCount(data.session.turn_count);
        setChatMessages((previous) => {
          let userReplaced = false;
          let assistantReplaced = false;

          const next = previous.map((messageItem) => {
            if (messageItem.id === pendingUserId) {
              userReplaced = true;
              return {
                id: `${data.turn.id}-user`,
                role: "user" as const,
                content: data.turn.user_message,
                createdAt: data.turn.created_at,
              };
            }

            if (messageItem.id === pendingAssistantId) {
              assistantReplaced = true;
              return {
                id: data.turn.id,
                role: "assistant" as const,
                content: "",
                createdAt: data.turn.created_at,
                pending: false,
                streaming: true,
              };
            }

            return messageItem;
          });

          if (!userReplaced) {
            next.push({
              id: `${data.turn.id}-user`,
              role: "user",
              content: data.turn.user_message,
              createdAt: data.turn.created_at,
            });
          }

          if (!assistantReplaced) {
            next.push({
              id: data.turn.id,
              role: "assistant",
              content: "",
              createdAt: data.turn.created_at,
              pending: false,
              streaming: true,
            });
          }

          return next;
        });
        streamAssistantMessage(data.turn.id, data.assistant_message, data.turn.created_at, data.debug);

        await Promise.all([
          queryClient.invalidateQueries({ queryKey: ["conversations"] }),
          queryClient.invalidateQueries({ queryKey: ["conversation-detail", data.session.id] }),
        ]);
      },
      onError: (error) => {
        setChatMessages((previous) =>
          previous.map((messageItem) =>
            messageItem.id === pendingAssistantId
              ? {
                  ...messageItem,
                  pending: false,
                  streaming: false,
                  content:
                    "抱歉，刚刚查询时网络有点波动，您可以再发一次，我会继续为您跟进。",
                }
              : messageItem
          )
        );
        messageApi.error(getErrorMessage(error, "文本测试请求失败"));
      },
    });
  };

  const handleReset = () => {
    clearTrackedTimers();
    setSessionId(null);
    setInputValue("");
    setChatMessages([]);
    setLatestDebug(null);
    setTurnCount(0);
  };

  return (
    <div>
      {contextHolder}
      <Typography.Title level={2}>文本测试窗口</Typography.Title>
      <Typography.Paragraph type="secondary">
        当前已支持咨询类和服务类的开发态测试链路。咨询类遵循“正式问答 &gt; 文档草稿回退 &gt; RAG 检索生成 &gt; 兜底”，服务类已支持送物、维修两个样板意图的多轮收集、确认和完成后澄清。
      </Typography.Paragraph>
      <Row gutter={[16, 16]}>
        <Col span={15}>
          <Card
            title="对话测试"
            extra={
              <Button icon={<ReloadOutlined />} onClick={handleReset}>
                新建会话
              </Button>
            }
          >
            <Space direction="vertical" style={{ width: "100%" }} size="middle">
              <div
                style={{
                  minHeight: 360,
                  border: "1px solid #f0f0f0",
                  borderRadius: 12,
                  padding: 16,
                  background: "#fafafa",
                  display: "flex",
                  flexDirection: "column",
                  gap: 12,
                }}
              >
                {chatMessages.length === 0 ? (
                  <Typography.Text type="secondary">
                    可测试示例：`wifi 密码是多少`、`给我送两瓶水`、`空调不制冷，快来修一下`
                  </Typography.Text>
                ) : (
                  chatMessages.map((messageItem) => {
                    const isUser = messageItem.role === "user";
                    const isPendingAssistant = !isUser && Boolean(messageItem.pending);
                    const isStreamingAssistant = !isUser && Boolean(messageItem.streaming);
                    const routeTraceLines = messageItem.debug
                      ? buildRouteTraceLinesFromDebug(messageItem.debug)
                      : [];
                    const evidencePanelItems = [
                      {
                        key: "knowledge-source",
                        label: "知识来源",
                        children: (
                          <Space direction="vertical" size={8} style={{ width: "100%" }}>
                            {messageItem.debug ? (
                              <Space size={[6, 6]} wrap>
                                <Tag color="gold">来源：{sourceLabels[messageItem.debug.source]}</Tag>
                                {messageItem.debug.knowledge_name ? (
                                  <Tag color="blue">知识：{messageItem.debug.knowledge_name}</Tag>
                                ) : null}
                                {messageItem.debug.knowledge_id ? (
                                  <Tag color="default">ID：{messageItem.debug.knowledge_id}</Tag>
                                ) : null}
                              </Space>
                            ) : null}

                            {messageItem.debug?.knowledge_evidences.length ? (
                              messageItem.debug.knowledge_evidences.map((evidenceItem, index) => (
                                <div
                                  key={`${messageItem.id}-evidence-${index}`}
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
                                        {ragRetrievalModeLabels[evidenceItem.retrieval_mode] ??
                                          evidenceItem.retrieval_mode}
                                      </Tag>
                                    ) : null}
                                    {evidenceItem.source === "rag" ? (
                                      (() => {
                                        const ragEmbeddingTag = formatRagEmbeddingTag(
                                          evidenceItem.embedding_provider,
                                          evidenceItem.embedding_model,
                                          evidenceItem.embedding_dimension
                                        );
                                        return ragEmbeddingTag ? (
                                          <Tag color="magenta">向量：{ragEmbeddingTag}</Tag>
                                        ) : null;
                                      })()
                                    ) : null}
                                    {evidenceItem.title ? (
                                      <Typography.Text strong>{evidenceItem.title}</Typography.Text>
                                    ) : null}
                                    <Typography.Text type="secondary">
                                      匹配度：{formatScore(evidenceItem.score)}
                                    </Typography.Text>
                                  </Space>
                                  <Typography.Paragraph
                                    style={{ margin: "8px 0 0", whiteSpace: "pre-wrap" }}
                                  >
                                    {evidenceItem.content}
                                  </Typography.Paragraph>
                                </div>
                              ))
                            ) : (
                              <Typography.Text type="secondary">未提供知识证据</Typography.Text>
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
                              <Typography.Text key={`${messageItem.id}-trace-${index}`}>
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
                        key={messageItem.id}
                        style={{
                          alignSelf: isUser ? "flex-end" : "flex-start",
                          maxWidth: "80%",
                          background: isUser ? "#1677ff" : "#ffffff",
                          color: isUser ? "#ffffff" : "rgba(0, 0, 0, 0.88)",
                          border: isUser
                            ? "none"
                            : isPendingAssistant
                              ? "1px dashed #91caff"
                              : isStreamingAssistant
                                ? "1px dashed #d9d9d9"
                                : "1px solid #f0f0f0",
                          boxShadow:
                            isPendingAssistant || isStreamingAssistant
                              ? "0 0 0 1px rgba(145, 202, 255, 0.12)"
                              : "none",
                          borderRadius: 12,
                          padding: "10px 12px",
                        }}
                      >
                        <Typography.Text style={{ color: isUser ? "#ffffff" : undefined }}>
                          {messageItem.content}
                        </Typography.Text>
                        {isPendingAssistant ? (
                          <div style={{ marginTop: 6 }}>
                            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                              <LoadingOutlined style={{ marginRight: 6 }} />
                              正在查询中...
                            </Typography.Text>
                          </div>
                        ) : null}
                        {isStreamingAssistant ? (
                          <div style={{ marginTop: 6 }}>
                            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
                              <LoadingOutlined style={{ marginRight: 6 }} />
                              正在生成回复...
                            </Typography.Text>
                          </div>
                        ) : null}
                        <div style={{ marginTop: 6 }}>
                          <Typography.Text
                            type={isUser ? undefined : "secondary"}
                            style={{ fontSize: 12, color: isUser ? "#dbeafe" : undefined }}
                          >
                            {isUser ? "用户" : "AI"} · {formatDateTime(messageItem.createdAt)}
                          </Typography.Text>
                        </div>
                        {!isUser && !isPendingAssistant && !isStreamingAssistant && messageItem.debug ? (
                          <Collapse
                            size="small"
                            style={{ marginTop: 10, background: "transparent" }}
                            items={evidencePanelItems}
                          />
                        ) : null}
                      </div>
                    );
                  })
                )}
              </div>
              <Input.TextArea
                rows={4}
                value={inputValue}
                onChange={(event) => setInputValue(event.target.value)}
                placeholder="请输入咨询类或服务类问题..."
              />
              <Space>
                <Button
                  type="primary"
                  icon={<SendOutlined />}
                  loading={sendMutation.isPending}
                  onClick={handleSend}
                >
                  发送测试
                </Button>
                <Typography.Text type="secondary">
                  当前会话：{sessionId ?? "尚未创建"}
                </Typography.Text>
              </Space>
            </Space>
          </Card>
        </Col>
        <Col span={9}>
          <Card title="调试面板">
            <Space direction="vertical" size="small" style={{ width: "100%" }}>
              <Tag color="blue">
                意图类型：
                {latestDebug ? intentTypeLabels[latestDebug.matched_intent_type] : "待识别"}
              </Tag>
              <Tag color="cyan">主意图：{latestDebug?.matched_intent ?? "待识别"}</Tag>
              <Tag color="gold">
                命中来源：{latestDebug ? sourceLabels[latestDebug.source] : "待识别"}
              </Tag>
              <Tag color="green">轮次数：{turnCount}</Tag>
              <Tag color="purple">
                服务状态：
                {latestDebug?.service_state
                  ? serviceStateLabels[latestDebug.service_state]
                  : "无"}
              </Tag>

              <Typography.Text strong>会话 ID</Typography.Text>
              <Typography.Text copyable={sessionId ? { text: sessionId } : false}>
                {sessionId ?? "尚未创建"}
              </Typography.Text>

              <Typography.Text strong>服务意图</Typography.Text>
              <Typography.Text>{latestDebug?.current_service_intent_name ?? "-"}</Typography.Text>

              <Typography.Text strong>命中问题</Typography.Text>
              <Typography.Text>{latestDebug?.matched_question ?? "-"}</Typography.Text>

              <Typography.Text strong>知识对象</Typography.Text>
              <Typography.Text>{latestDebug?.knowledge_name ?? "-"}</Typography.Text>

              <Typography.Text strong>知识 ID</Typography.Text>
              <Typography.Text>{latestDebug?.knowledge_id ?? "-"}</Typography.Text>

              <Typography.Text strong>匹配置信度</Typography.Text>
              <Typography.Text>{formatPercent(latestDebug?.confidence)}</Typography.Text>

              <Typography.Text strong>回复策略</Typography.Text>
              <Typography.Text>{latestDebug?.reply_strategy ?? "-"}</Typography.Text>

              <Typography.Text strong>大模型提供方</Typography.Text>
              <Typography.Text>{latestDebug?.llm_provider ?? "-"}</Typography.Text>

              <Typography.Text strong>大模型模型</Typography.Text>
              <Typography.Text>{latestDebug?.llm_model ?? "-"}</Typography.Text>

              <Typography.Text strong>大模型错误</Typography.Text>
              <Typography.Text>{latestDebug?.llm_error ?? "-"}</Typography.Text>

              <Typography.Text strong>缺失槽位</Typography.Text>
              <Typography.Text>{latestDebug?.missing_slots.join("、") || "-"}</Typography.Text>

              <Typography.Text strong>排队意图</Typography.Text>
              <Typography.Text>{renderQueuedIntentSummary(latestDebug?.queued_intents ?? [])}</Typography.Text>

              <Typography.Text strong>澄清原因</Typography.Text>
              <Typography.Text>{latestDebug?.clarification_reason ?? "-"}</Typography.Text>

              <Typography.Text strong>4轮总结轮次</Typography.Text>
              <Typography.Text>
                {typeof latestDebug?.service_periodic_summary_turn === "number"
                  ? String(latestDebug.service_periodic_summary_turn)
                  : "-"}
              </Typography.Text>

              <Typography.Text strong>4轮总结内容</Typography.Text>
              <Typography.Text style={{ whiteSpace: "pre-wrap" }}>
                {latestDebug?.service_periodic_summary_text ?? "-"}
              </Typography.Text>

              <Typography.Text strong>已收集槽位</Typography.Text>
              <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
                {formatStructuredValue(latestDebug?.collected_slots)}
              </pre>

              <Typography.Text strong>模拟动作</Typography.Text>
              <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
                {formatStructuredValue(latestDebug?.simulated_action)}
              </pre>

              <Typography.Text strong>兜底原因</Typography.Text>
              <Typography.Text>{latestDebug?.fallback_reason ?? "-"}</Typography.Text>
            </Space>
          </Card>
        </Col>
      </Row>
    </div>
  );
}
