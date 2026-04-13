import axios from "axios";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Alert, Button, Card, Modal, Space, Table, Tooltip, Typography, message } from "antd";
import { useMemo, useState } from "react";

import { useAuth } from "../features/auth/AuthContext";
import { downloadCollectionTemplate, importCollectionForm } from "../services/knowledge";
import type { CollectionImportError, CollectionImportResponse } from "../types/knowledge";

const qaImportFieldLabels: Record<string, string> = {
  question: "问题",
  intent_name: "意图名称",
  intent_code: "意图编码",
  standard_answer: "回复答案",
  qa_category: "问答类别",
  similar_questions: "相似问法",
  answer_mode: "回复方式",
  manual_transfer_round: "n次转人工",
  action_type: "动作类型",
  transfer_target_name: "号码名称",
  transfer_target_number: "号码",
  work_order_type_id: "工单类型id",
  required_slot_keys: "必填槽位",
  optional_slot_keys: "选填槽位",
  slot_keys: "槽位",
  validity_type: "答案有效期",
  valid_from: "答案有效期开始时间",
  valid_to: "答案有效期结束时间",
  tags: "标签",
};

const collectionImportSlotFields = new Set(["required_slot_keys", "optional_slot_keys", "slot_keys"]);

function isSlotImportError(error: CollectionImportError) {
  const field = (error.field ?? "").trim();
  if (field && collectionImportSlotFields.has(field)) {
    return true;
  }

  return error.message.toLowerCase().includes("unknown slot");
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

export function CollectionFormConfigPage() {
  const queryClient = useQueryClient();
  const { currentHotel } = useAuth();
  const [messageApi, contextHolder] = message.useMessage();
  const [selectedImportFile, setSelectedImportFile] = useState<File | null>(null);
  const [importResultOpen, setImportResultOpen] = useState(false);
  const [importResult, setImportResult] = useState<CollectionImportResponse | null>(null);

  const importMutation = useMutation({
    mutationFn: importCollectionForm,
    onSuccess: async (data) => {
      setImportResult(data);
      setImportResultOpen(true);
      setSelectedImportFile(null);

      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["qa-pairs"] }),
        queryClient.invalidateQueries({ queryKey: ["service-config"] }),
      ]);

      if (data.failure_count > 0) {
        messageApi.warning(`导入完成：成功 ${data.success_count} 条，失败 ${data.failure_count} 条`);
      } else {
        messageApi.success(`导入成功，共 ${data.success_count} 条`);
      }
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "信息采集表导入失败"));
    },
  });

  const importErrorColumns = useMemo(
    () => [
      {
        title: "工作表",
        dataIndex: "sheet_name",
        key: "sheet_name",
        width: 130,
      },
      {
        title: "行号",
        dataIndex: "row_number",
        key: "row_number",
        width: 80,
      },
      {
        title: "字段",
        dataIndex: "field",
        key: "field",
        width: 160,
        render: (value: string | null) => (value ? qaImportFieldLabels[value] ?? value : "-"),
      },
      {
        title: "错误原因",
        dataIndex: "message",
        key: "message",
        render: (value: string, record: CollectionImportError) =>
          isSlotImportError(record) ? (
            <Space size={6}>
              <Typography.Text type="danger">{value}</Typography.Text>
            </Space>
          ) : (
            <Typography.Text>{value}</Typography.Text>
          ),
      },
      {
        title: "原始值",
        dataIndex: "raw_value",
        key: "raw_value",
        render: (value: string | null) => (value ? <Typography.Text code>{value}</Typography.Text> : "-"),
      },
    ],
    []
  );

  const slotImportErrorCount = useMemo(
    () => (importResult?.errors ?? []).filter((item) => isSlotImportError(item)).length,
    [importResult?.errors]
  );

  async function handleDownloadCollectionTemplate() {
    try {
      await downloadCollectionTemplate();
      messageApi.success("模板下载成功");
    } catch (error) {
      messageApi.error(getErrorMessage(error, "模板下载失败"));
    }
  }

  function handleImport() {
    if (!selectedImportFile) {
      messageApi.warning("请先选择 Excel 文件");
      return;
    }

    importMutation.mutate(selectedImportFile);
  }

  return (
    <div>
      {contextHolder}
      <Typography.Title level={2}>一键信息采集表</Typography.Title>
      <Typography.Paragraph type="secondary">
        当前酒店：{currentHotel?.name ?? "未选择"}。通过统一模板一次性导入咨询配置、服务配置、转接配置和词典配置。
      </Typography.Paragraph>

      <Space direction="vertical" size="middle" style={{ width: "100%" }}>
        <Card title="配置指导">
          <Space direction="vertical" size={10} style={{ width: "100%" }}>
            <Typography.Text>1. 先下载模板，按工作表填写：咨询类问题、服务类意图、转接类意图、词典配置。</Typography.Text>
            <Typography.Text>
              2. 三类业务表支持整表留空；只有“问题/意图名称有值但回复为空”时才会判定失败并提示行号。
            </Typography.Text>
            <Typography.Text>
              3. 号码有值时动作自动按“播报转人工”，号码为空则默认“仅播报”；工单ID为空则不下工单。
            </Typography.Text>
            <Typography.Text>
              4. 服务类槽位可填中文名称或槽位编码（多个值可用顿号、逗号分隔）；不填则表示不绑定槽位。
            </Typography.Text>
            <Typography.Text>
              5. 咨询问题会按问题去重；词典配置按尽量入库处理，不做失败校验。
            </Typography.Text>
          </Space>
        </Card>

        <Card title="上传导入">
          <Space direction="vertical" size="middle" style={{ width: "100%" }}>
            <Space wrap>
              <Tooltip title="下载最新采集模板，包含配置说明和各业务工作表。">
                <Button onClick={handleDownloadCollectionTemplate}>下载模板</Button>
              </Tooltip>
              <Tooltip title="按当前选择文件执行导入，成功与失败会在结果弹窗展示。">
                <Button type="primary" onClick={handleImport} loading={importMutation.isPending}>
                  开始导入
                </Button>
              </Tooltip>
            </Space>
            <Tooltip title="支持 .xlsx/.xlsm 文件；建议使用系统模板填写后上传。">
              <input
                type="file"
                accept=".xlsx,.xlsm,.xltx,.xltm"
                onChange={(event) => {
                  setSelectedImportFile(event.target.files?.[0] ?? null);
                }}
              />
            </Tooltip>
            <Typography.Text>
              {selectedImportFile ? `已选择：${selectedImportFile.name}` : "尚未选择 Excel 文件"}
            </Typography.Text>
          </Space>
        </Card>
      </Space>

      <Modal
        title="信息采集表导入结果"
        open={importResultOpen}
        onCancel={() => setImportResultOpen(false)}
        footer={
          <Button type="primary" onClick={() => setImportResultOpen(false)}>
            关闭
          </Button>
        }
        width={900}
      >
        <Space direction="vertical" size="middle" style={{ width: "100%" }}>
          <Typography.Text>
            总行数：{importResult?.total_rows ?? 0}，成功：{importResult?.success_count ?? 0}，失败：
            {importResult?.failure_count ?? 0}
          </Typography.Text>
          <Typography.Text>
            咨询成功：{importResult?.consultation_success_count ?? 0}，服务成功：
            {importResult?.service_success_count ?? 0}，转接成功：
            {importResult?.transfer_success_count ?? 0}
          </Typography.Text>
          <Typography.Text>词典配置成功：{importResult?.item_catalog_success_count ?? 0}</Typography.Text>
          {slotImportErrorCount > 0 ? (
            <Alert
              type="error"
              showIcon
              message={`检测到 ${slotImportErrorCount} 条槽位配置错误`}
              description="请检查“必填槽位/选填槽位”列：使用模板中定义的中文槽位名称或槽位编码（slot_key），多个值可用中文顿号、逗号分隔。"
            />
          ) : null}
          {(importResult?.errors.length ?? 0) > 0 ? (
            <Table<CollectionImportError>
              rowKey={(record) => `${record.sheet_name}-${record.row_number}-${record.field ?? "unknown"}-${record.message}`}
              dataSource={importResult?.errors ?? []}
              columns={importErrorColumns}
              pagination={false}
            />
          ) : (
            <Typography.Text type="secondary">本次导入没有发现错误。</Typography.Text>
          )}
        </Space>
      </Modal>
    </div>
  );
}
