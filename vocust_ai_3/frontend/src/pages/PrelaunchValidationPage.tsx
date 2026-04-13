import { DownloadOutlined, PlayCircleOutlined, ReloadOutlined } from "@ant-design/icons";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import axios from "axios";
import { Button, Card, Empty, Input, Space, Table, Tag, Tooltip, Typography, message } from "antd";
import { useEffect, useMemo, useState } from "react";

import {
  exportBatchTestTaskResult,
  fetchBatchTestTaskDetail,
  fetchBatchTestTasks,
  uploadAndRunBatchTest,
} from "../services/prelaunchValidation";
import type { ConversationIntentType, ConversationSource } from "../types/conversation";
import type {
  BatchTestCaseResult,
  BatchTestTask,
  BatchTestTaskDetail,
  BatchTestTaskStatus,
} from "../types/prelaunchValidation";

const taskStatusColors: Record<BatchTestTaskStatus, string> = {
  running: "processing",
  completed: "green",
  failed: "red",
};

const taskStatusLabels: Record<BatchTestTaskStatus, string> = {
  running: "执行中",
  completed: "已完成",
  failed: "失败",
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

function shortTaskId(value: string) {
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
  const text = String(value).trim();
  return text || "-";
}

function renderPreviewCell(value: unknown, maxWidth = 260) {
  const text = formatStructuredValue(value);
  if (text === "-") {
    return "-";
  }
  return (
    <Tooltip title={<pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>{text}</pre>} placement="topLeft">
      <Typography.Text
        style={{
          display: "inline-block",
          maxWidth,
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

function renderMatchTag(value: boolean | null) {
  if (value === null) {
    return <Tag>未校验</Tag>;
  }
  return <Tag color={value ? "green" : "red"}>{value ? "一致" : "不一致"}</Tag>;
}

function renderOverallTag(value: boolean | null) {
  if (value === null) {
    return <Tag>未判定</Tag>;
  }
  return <Tag color={value ? "green" : "red"}>{value ? "通过" : "失败"}</Tag>;
}

export function PrelaunchValidationPage() {
  const queryClient = useQueryClient();
  const [messageApi, contextHolder] = message.useMessage();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [taskSearchKeyword, setTaskSearchKeyword] = useState("");

  const tasksQuery = useQuery({
    queryKey: ["prelaunch-validation", "tasks"],
    queryFn: fetchBatchTestTasks,
  });

  const detailQuery = useQuery({
    queryKey: ["prelaunch-validation", "task", selectedTaskId],
    queryFn: () => fetchBatchTestTaskDetail(selectedTaskId as string),
    enabled: Boolean(selectedTaskId),
  });

  useEffect(() => {
    const taskItems = tasksQuery.data?.items ?? [];
    if (!taskItems.length) {
      if (selectedTaskId) {
        setSelectedTaskId(null);
      }
      return;
    }
    const hasSelectedTask = selectedTaskId ? taskItems.some((item) => item.id === selectedTaskId) : false;
    if (!hasSelectedTask) {
      setSelectedTaskId(taskItems[0].id);
    }
  }, [selectedTaskId, tasksQuery.data?.items]);

  const uploadMutation = useMutation({
    mutationFn: uploadAndRunBatchTest,
    onSuccess: async (detail) => {
      queryClient.setQueryData(["prelaunch-validation", "task", detail.id], detail);
      setSelectedTaskId(detail.id);
      setSelectedFile(null);
      await queryClient.invalidateQueries({ queryKey: ["prelaunch-validation", "tasks"] });
      messageApi.success(
        `批量测试完成：总 ${detail.total_cases}，通过 ${detail.passed_cases}，失败 ${detail.failed_cases}，未判定 ${detail.unjudged_cases}`
      );
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "批量测试执行失败"));
    },
  });

  const exportMutation = useMutation({
    mutationFn: exportBatchTestTaskResult,
    onSuccess: () => {
      messageApi.success("测试结果导出成功");
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "测试结果导出失败"));
    },
  });

  const visibleTasks = useMemo(() => {
    const sourceItems = tasksQuery.data?.items ?? [];
    const keyword = taskSearchKeyword.trim().toLowerCase();
    if (!keyword) {
      return sourceItems;
    }
    return sourceItems.filter((item) => {
      const id = item.id.toLowerCase();
      const fileName = item.file_name.toLowerCase();
      return id.includes(keyword) || fileName.includes(keyword);
    });
  }, [taskSearchKeyword, tasksQuery.data?.items]);

  const taskColumns = useMemo(
    () => [
      {
        title: "任务ID",
        dataIndex: "id",
        width: 160,
        render: (value: string) => <Typography.Text copyable={{ text: value }}>{shortTaskId(value)}</Typography.Text>,
      },
      {
        title: "文件名",
        dataIndex: "file_name",
        width: 220,
        render: (value: string) => renderPreviewCell(value, 200),
      },
      {
        title: "状态",
        dataIndex: "status",
        width: 110,
        render: (value: BatchTestTaskStatus) => <Tag color={taskStatusColors[value]}>{taskStatusLabels[value]}</Tag>,
      },
      { title: "总用例", dataIndex: "total_cases", width: 90 },
      { title: "通过", dataIndex: "passed_cases", width: 90 },
      { title: "失败", dataIndex: "failed_cases", width: 90 },
      { title: "未判定", dataIndex: "unjudged_cases", width: 90 },
      { title: "解析错误", dataIndex: "parse_error_count", width: 100 },
      {
        title: "创建时间",
        dataIndex: "created_at",
        width: 170,
        render: (value: string) => formatDateTime(value),
      },
    ],
    []
  );

  const caseColumns = useMemo(
    () => [
      { title: "行号", dataIndex: "row_number", width: 70, fixed: "left" as const },
      { title: "问题", dataIndex: "question", width: 220, render: (value: string) => renderPreviewCell(value, 200) },
      {
        title: "期望回复",
        dataIndex: "expected_reply",
        width: 180,
        render: (value: string | null) => renderPreviewCell(value, 160),
      },
      {
        title: "实际回复",
        dataIndex: "actual_reply",
        width: 220,
        render: (value: string | null) => renderPreviewCell(value, 200),
      },
      {
        title: "期望意图",
        dataIndex: "expected_intent",
        width: 140,
        render: (value: string | null) => value || "-",
      },
      {
        title: "实际意图",
        dataIndex: "actual_intent",
        width: 140,
        render: (value: string | null) => value || "-",
      },
      {
        title: "期望意图类型",
        dataIndex: "expected_intent_type",
        width: 140,
        render: (value: string | null) => value || "-",
      },
      {
        title: "实际意图类型",
        dataIndex: "actual_intent_type",
        width: 130,
        render: (value: ConversationIntentType | null) => (value ? intentTypeLabels[value] ?? value : "-"),
      },
      {
        title: "期望来源",
        dataIndex: "expected_source",
        width: 130,
        render: (value: string | null) => value || "-",
      },
      {
        title: "实际来源",
        dataIndex: "actual_source",
        width: 130,
        render: (value: ConversationSource | null) => (value ? sourceLabels[value] ?? value : "-"),
      },
      {
        title: "期望槽位",
        dataIndex: "expected_slots",
        width: 180,
        render: (value: Record<string, unknown> | null) => renderPreviewCell(value, 160),
      },
      {
        title: "实际槽位",
        dataIndex: "actual_slots",
        width: 220,
        render: (value: Record<string, unknown>) => renderPreviewCell(value, 200),
      },
      {
        title: "回复校验",
        dataIndex: "reply_match",
        width: 100,
        render: (value: boolean | null) => renderMatchTag(value),
      },
      {
        title: "意图校验",
        dataIndex: "intent_match",
        width: 100,
        render: (value: boolean | null) => renderMatchTag(value),
      },
      {
        title: "类型校验",
        dataIndex: "intent_type_match",
        width: 100,
        render: (value: boolean | null) => renderMatchTag(value),
      },
      {
        title: "来源校验",
        dataIndex: "source_match",
        width: 100,
        render: (value: boolean | null) => renderMatchTag(value),
      },
      {
        title: "槽位校验",
        dataIndex: "slots_match",
        width: 100,
        render: (value: boolean | null) => renderMatchTag(value),
      },
      {
        title: "总体判定",
        dataIndex: "overall_match",
        width: 100,
        render: (value: boolean | null) => renderOverallTag(value),
      },
      { title: "补全轮次", dataIndex: "auto_completed_turns", width: 100 },
      {
        title: "会话ID",
        dataIndex: "session_id",
        width: 160,
        render: (value: string | null) =>
          value ? <Typography.Text copyable={{ text: value }}>{shortTaskId(value)}</Typography.Text> : "-",
      },
      {
        title: "错误信息",
        dataIndex: "error_message",
        width: 220,
        render: (value: string | null) => renderPreviewCell(value, 200),
      },
    ],
    []
  );

  const parseErrorColumns = useMemo(
    () => [
      { title: "行号", dataIndex: "row_number", width: 100 },
      { title: "错误原因", dataIndex: "message" },
    ],
    []
  );

  const selectedTaskDetail = detailQuery.data as BatchTestTaskDetail | undefined;

  return (
    <div>
      {contextHolder}
      <Typography.Title level={2}>上线前验证（黄金集）</Typography.Title>
      <Typography.Paragraph type="secondary">
        支持导入 `xlsx/xlsm/xltx/xltm/txt/csv` 批量问题集。`问题`为必填，其他“正确xxx”字段为选填；填了就严格按完全一致校验，不填则不参与判定。
      </Typography.Paragraph>

      <Space direction="vertical" size="middle" style={{ width: "100%" }}>
        <Card title="执行批量测试">
          <Space direction="vertical" size="middle" style={{ width: "100%" }}>
            <Space wrap>
              <input
                type="file"
                accept=".xlsx,.xlsm,.xltx,.xltm,.txt,.csv"
                onChange={(event) => {
                  setSelectedFile(event.target.files?.[0] ?? null);
                }}
              />
              <Button
                type="primary"
                icon={<PlayCircleOutlined />}
                onClick={() => {
                  if (!selectedFile) {
                    messageApi.warning("请先选择批量测试文件");
                    return;
                  }
                  uploadMutation.mutate(selectedFile);
                }}
                loading={uploadMutation.isPending}
              >
                上传并执行
              </Button>
            </Space>
            <Typography.Text type={selectedFile ? undefined : "secondary"}>
              {selectedFile ? `已选择：${selectedFile.name}` : "未选择文件"}
            </Typography.Text>
          </Space>
        </Card>

        <Card
          title="任务列表"
          extra={
            <Space>
              <Input.Search
                allowClear
                placeholder="按任务ID或文件名搜索"
                value={taskSearchKeyword}
                onChange={(event) => setTaskSearchKeyword(event.target.value)}
                style={{ width: 240 }}
              />
              <Button icon={<ReloadOutlined />} onClick={() => tasksQuery.refetch()} loading={tasksQuery.isFetching}>
                刷新
              </Button>
            </Space>
          }
        >
          <Table<BatchTestTask>
            rowKey="id"
            dataSource={visibleTasks}
            columns={taskColumns}
            loading={tasksQuery.isFetching}
            size="small"
            scroll={{ x: 1200 }}
            pagination={{ pageSize: 8, showSizeChanger: false }}
            rowClassName={(record) => (record.id === selectedTaskId ? "ant-table-row-selected" : "")}
            onRow={(record) => ({
              onClick: () => setSelectedTaskId(record.id),
            })}
            locale={{ emptyText: <Empty description="暂无批量测试任务" /> }}
          />
        </Card>

        <Card
          title="任务详情"
          extra={
            <Space>
              <Button
                icon={<DownloadOutlined />}
                disabled={!selectedTaskId}
                loading={exportMutation.isPending}
                onClick={() => {
                  if (selectedTaskId) {
                    exportMutation.mutate(selectedTaskId);
                  }
                }}
              >
                导出结果
              </Button>
              <Button
                icon={<ReloadOutlined />}
                onClick={() => detailQuery.refetch()}
                disabled={!selectedTaskId}
                loading={detailQuery.isFetching}
              >
                刷新详情
              </Button>
            </Space>
          }
        >
          {!selectedTaskId ? (
            <Empty description="请先选择任务" />
          ) : detailQuery.isLoading ? (
            <Typography.Text type="secondary">详情加载中...</Typography.Text>
          ) : !selectedTaskDetail ? (
            <Empty description="任务详情不存在" />
          ) : (
            <Space direction="vertical" size="middle" style={{ width: "100%" }}>
              <Space wrap>
                <Tag>状态：{taskStatusLabels[selectedTaskDetail.status]}</Tag>
                <Tag>总用例：{selectedTaskDetail.total_cases}</Tag>
                <Tag color="green">通过：{selectedTaskDetail.passed_cases}</Tag>
                <Tag color="red">失败：{selectedTaskDetail.failed_cases}</Tag>
                <Tag>未判定：{selectedTaskDetail.unjudged_cases}</Tag>
                <Tag>解析错误：{selectedTaskDetail.parse_error_count}</Tag>
                <Tag>创建时间：{formatDateTime(selectedTaskDetail.created_at)}</Tag>
                <Tag>完成时间：{formatDateTime(selectedTaskDetail.completed_at)}</Tag>
              </Space>

              {selectedTaskDetail.parse_errors.length > 0 ? (
                <Card size="small" title="解析错误">
                  <Table
                    rowKey={(record) => `${record.row_number}-${record.message}`}
                    columns={parseErrorColumns}
                    dataSource={selectedTaskDetail.parse_errors}
                    pagination={false}
                    size="small"
                  />
                </Card>
              ) : null}

              <Table<BatchTestCaseResult>
                rowKey="id"
                columns={caseColumns}
                dataSource={selectedTaskDetail.case_results}
                size="small"
                scroll={{ x: 3200 }}
                pagination={{
                  pageSize: 20,
                  showSizeChanger: true,
                  pageSizeOptions: ["20", "50", "100"],
                }}
                locale={{ emptyText: <Empty description="暂无用例结果" /> }}
              />
            </Space>
          )}
        </Card>
      </Space>
    </div>
  );
}
