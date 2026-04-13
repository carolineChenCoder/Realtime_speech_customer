import axios from "axios";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Card,
  Checkbox,
  Collapse,
  Empty,
  Form,
  Input,
  InputNumber,
  Modal,
  Pagination,
  Popconfirm,
  Segmented,
  Select,
  Space,
  Switch,
  Table,
  Tabs,
  Tag,
  Typography,
  message,
} from "antd";
import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";

import { useAuth } from "../features/auth/AuthContext";
import {
  applyIndustryPreset,
  applyItemCatalogTemplate,
  createIntentSlotBinding,
  createItemCatalogItem,
  createServiceIntent,
  createSlotDefinition,
  deleteIntentSlotBinding,
  deleteItemCatalogItem,
  deleteServiceIntent,
  deleteSlotDefinition,
  fetchIntentSlotBindings,
  fetchItemCatalog,
  fetchItemCatalogTemplate,
  fetchIndustryPreset,
  fetchRetrievalStrategyConfig,
  fetchServiceIntents,
  fetchSlotDefinitions,
  importItemCatalog,
  updateIntentSlotBinding,
  updateItemCatalogItem,
  updateRetrievalStrategyConfig,
  updateServiceIntent,
  updateSlotDefinition,
} from "../services/serviceConfig";
import type {
  IndustryPresetApplyIntentSelectionPayload,
  IndustryPresetApplySlotSelectionPayload,
  IndustryPresetIntentRecord,
  IntentSlotBindingPayload,
  IntentSlotBindingRecord,
  ItemCatalogPayload,
  ItemCatalogTemplateRecord,
  ItemCatalogRecord,
  RetrievalStrategyConfigPayload,
  ServiceExecutionWindow,
  ServiceIntentPayload,
  ServiceIntentRecord,
  SlotDefinitionPayload,
  SlotDefinitionRecord,
} from "../types/serviceConfig";

const slotTypeLabels = {
  text: "文本",
  number: "数字",
  single_select: "单选",
  multi_select: "多选",
  boolean: "布尔",
  datetime: "时间",
  location_text: "位置文本",
};

const actionTypeOptions = [
  { value: "broadcast", label: "播报" },
  { value: "broadcast_and_manual", label: "播报转人工" },
  { value: "broadcast_and_end", label: "播报挂断" },
];

const actionTypeLabels: Record<string, string> = {
  broadcast: "播报",
  broadcast_and_manual: "播报转人工",
  broadcast_and_end: "播报挂断",
};

const validityTypeOptions = [
  { value: "permanent", label: "永久生效" },
  { value: "fixed_time", label: "固定时效" },
  { value: "cycle_time", label: "循环时效" },
];

const validityTypeLabels: Record<string, string> = {
  permanent: "永久生效",
  fixed_time: "固定时效",
  cycle_time: "循环时效",
};

const serviceExecutionModeOptions = [
  { value: "collect_and_execute", label: "提槽并执行" },
  { value: "manual_transfer", label: "转人工" },
];

const serviceExecutionModeLabels: Record<string, string> = {
  collect_and_execute: "提槽并执行",
  manual_transfer: "转人工",
};

const itemGuideTriggerModeOptions = [
  { value: "first_hit_always", label: "首次命中必触发" },
  { value: "missing_quantity", label: "仅缺少数量时触发" },
];

const weekdayOptions = [
  { value: 1, label: "周一" },
  { value: 2, label: "周二" },
  { value: 3, label: "周三" },
  { value: 4, label: "周四" },
  { value: 5, label: "周五" },
  { value: 6, label: "周六" },
  { value: 7, label: "周日" },
];

const HOTEL_INDUSTRY_CODE = "hotel";
const ITEM_CATALOG_TEMPLATE_CODE = "hotel-items-default";

interface PresetSlotSelectionState {
  enabled: boolean;
  isRequired: boolean;
}

interface PresetIntentSelectionState {
  enabled: boolean;
  slots: Record<string, PresetSlotSelectionState>;
}

type PresetSelectionStateMap = Record<string, PresetIntentSelectionState>;
type BindingViewMode = "grouped" | "flat";

function buildPresetSelectionState(intents: IndustryPresetIntentRecord[]): PresetSelectionStateMap {
  const state: PresetSelectionStateMap = {};
  for (const intent of intents) {
    state[intent.intent_code] = {
      enabled: true,
      slots: Object.fromEntries(
        intent.slots.map((slot) => [
          slot.slot_key,
          {
            enabled: true,
            isRequired: slot.is_required_default,
          },
        ])
      ),
    };
  }
  return state;
}

function splitLines(value?: string) {
  if (!value) {
    return [];
  }

  return value
    .split("\n")
    .map((item) => item.trim())
    .filter(Boolean);
}

function normalizeOptionalText(value?: string | null) {
  const normalized = value?.trim();
  return normalized ? normalized : null;
}

function formatDateTime(value?: string | null) {
  if (!value) {
    return "-";
  }

  return value.replace("T", " ").slice(0, 16);
}

function formatDateTimeForInput(value?: string | null) {
  if (!value) {
    return undefined;
  }

  return value.slice(0, 16);
}

function formatDateForInput(value?: string | null) {
  if (!value) {
    return undefined;
  }

  return value.slice(0, 10);
}

function formatTimeForInput(value?: string | null) {
  if (!value || value.length < 16) {
    return undefined;
  }

  return value.slice(11, 16);
}

function composeDateTimeLocal(date?: string, time?: string) {
  const normalizedDate = (date ?? "").trim();
  if (!normalizedDate) {
    return null;
  }

  const normalizedTime = (time ?? "").trim() || "00:00";
  return `${normalizedDate}T${normalizedTime}`;
}

function formatCycleValiditySummary(validFrom?: string | null, validTo?: string | null) {
  const startDate = formatDateForInput(validFrom) ?? "未设置开始日期";
  const endDate = formatDateForInput(validTo) ?? "未设置结束日期";
  const startTime = formatTimeForInput(validFrom) ?? "00:00";
  const endTime = formatTimeForInput(validTo) ?? "23:59";
  return `${startDate} ~ ${endDate}（每天 ${startTime} ~ ${endTime}）`;
}

function renderItemOptionPromptPreview(record: ItemCatalogRecord) {
  const optionValues = (record.option_values ?? []).map((item) => item.trim()).filter(Boolean);
  if (!optionValues.length) {
    return "-";
  }

  const optionsText = optionValues.join("、");
  const customPrompt = (record.option_prompt ?? "").trim();
  if (!customPrompt) {
    return `我们有${optionsText}，请问您要哪一种？`;
  }

  return customPrompt.split("{options}").join(optionsText);
}

interface ItemSearchTarget {
  item_name: string;
  aliases?: string[];
  option_values?: string[];
}

function itemMatchesKeyword(record: ItemSearchTarget, keyword: string) {
  const normalizedKeyword = keyword.trim().toLocaleLowerCase("zh-CN");
  if (!normalizedKeyword) {
    return true;
  }

  const candidates = [record.item_name, ...(record.aliases ?? []), ...(record.option_values ?? [])];
  return candidates.some((value) => value.toLocaleLowerCase("zh-CN").includes(normalizedKeyword));
}

function includesSearchKeyword(value: string | null | undefined, normalizedKeyword: string) {
  if (!value) {
    return false;
  }
  return value.toLocaleLowerCase("zh-CN").includes(normalizedKeyword);
}

function serviceIntentMatchesKeyword(record: ServiceIntentRecord, keyword: string) {
  const normalizedKeyword = keyword.trim().toLocaleLowerCase("zh-CN");
  if (!normalizedKeyword) {
    return true;
  }

  const candidates = [
    record.intent_name,
    record.intent_code,
    record.description ?? "",
    ...record.example_utterances,
    record.transfer_target_name ?? "",
    record.transfer_target_number ?? "",
    record.work_order_type_id ?? "",
  ];
  return candidates.some((value) => includesSearchKeyword(value, normalizedKeyword));
}

function slotMatchesKeyword(record: SlotDefinitionRecord, keyword: string) {
  const normalizedKeyword = keyword.trim().toLocaleLowerCase("zh-CN");
  if (!normalizedKeyword) {
    return true;
  }

  const candidates = [
    record.slot_name,
    record.slot_key,
    record.slot_type,
    record.default_value ?? "",
    record.follow_up_prompt ?? "",
    record.clarify_prompt ?? "",
    record.confirm_label ?? "",
    ...record.enum_options,
    ...record.validation_rules,
  ];
  return candidates.some((value) => includesSearchKeyword(value, normalizedKeyword));
}

function normalizeWeekdays(value: unknown): number[] {
  if (!Array.isArray(value)) {
    return [];
  }

  const deduped = Array.from(
    new Set(
      value
        .map((item) => (typeof item === "number" ? item : Number(item)))
        .filter((day) => Number.isInteger(day) && day >= 1 && day <= 7)
    )
  );

  return deduped.sort((a, b) => a - b);
}

function formatExecutionWindowSummary(window: ServiceExecutionWindow) {
  const modeLabel = serviceExecutionModeLabels[window.mode] ?? window.mode;
  const weekdaysLabel =
    window.weekdays.length > 0
      ? window.weekdays
          .map((day) => weekdayOptions.find((option) => option.value === day)?.label ?? `周${day}`)
          .join("、")
      : "每天";
  const start = window.start_time ?? "00:00";
  const end = window.end_time ?? "23:59";
  return `${weekdaysLabel} ${start}~${end}：${modeLabel}`;
}

function prettyJson(value: unknown) {
  return JSON.stringify(value ?? {}, null, 2);
}

function parseJsonObject(value: string | undefined, fieldLabel: string) {
  const source = (value ?? "").trim();
  if (!source) {
    return {};
  }

  let payload: unknown;
  try {
    payload = JSON.parse(source);
  } catch {
    throw new Error(`${fieldLabel} 不是合法 JSON`);
  }

  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error(`${fieldLabel} 必须是 JSON 对象`);
  }

  return payload as Record<string, unknown>;
}

function normalizeStringArray(value: unknown) {
  if (!Array.isArray(value)) {
    return [];
  }

  return value
    .map((item) => (typeof item === "string" ? item.trim() : ""))
    .filter(Boolean);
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

interface ServiceConfigPageProps {
  pageType?: "service" | "item_catalog";
}

export function ServiceConfigPage({ pageType = "service" }: ServiceConfigPageProps) {
  const isItemCatalogPage = pageType === "item_catalog";
  const itemImportInputRef = useRef<HTMLInputElement | null>(null);
  const queryClient = useQueryClient();
  const { currentHotel } = useAuth();
  const [messageApi, contextHolder] = message.useMessage();
  const [intentOpen, setIntentOpen] = useState(false);
  const [slotOpen, setSlotOpen] = useState(false);
  const [bindingOpen, setBindingOpen] = useState(false);
  const [itemOpen, setItemOpen] = useState(false);
  const [industryPresetSelections, setIndustryPresetSelections] = useState<PresetSelectionStateMap>({});
  const [bindingViewMode, setBindingViewMode] = useState<BindingViewMode>("grouped");
  const [activeIntent, setActiveIntent] = useState<ServiceIntentRecord | null>(null);
  const [activeSlot, setActiveSlot] = useState<SlotDefinitionRecord | null>(null);
  const [activeBinding, setActiveBinding] = useState<IntentSlotBindingRecord | null>(null);
  const [activeItem, setActiveItem] = useState<ItemCatalogRecord | null>(null);
  const [selectedServiceIntentIds, setSelectedServiceIntentIds] = useState<string[]>([]);
  const [selectedSlotIds, setSelectedSlotIds] = useState<string[]>([]);
  const [selectedBindingIds, setSelectedBindingIds] = useState<string[]>([]);
  const [selectedItemIds, setSelectedItemIds] = useState<string[]>([]);
  const [serviceIntentSearchInput, setServiceIntentSearchInput] = useState("");
  const [serviceIntentSearchKeyword, setServiceIntentSearchKeyword] = useState("");
  const [serviceIntentPage, setServiceIntentPage] = useState(1);
  const [serviceIntentPageSize, setServiceIntentPageSize] = useState(20);
  const [slotSearchInput, setSlotSearchInput] = useState("");
  const [slotSearchKeyword, setSlotSearchKeyword] = useState("");
  const [slotPage, setSlotPage] = useState(1);
  const [slotPageSize, setSlotPageSize] = useState(20);
  const [bindingSearchInput, setBindingSearchInput] = useState("");
  const [bindingSearchKeyword, setBindingSearchKeyword] = useState("");
  const [bindingPage, setBindingPage] = useState(1);
  const [bindingPageSize, setBindingPageSize] = useState(20);
  const [itemCatalogSearchInput, setItemCatalogSearchInput] = useState("");
  const [itemCatalogSearchKeyword, setItemCatalogSearchKeyword] = useState("");
  const [itemTemplateSearchInput, setItemTemplateSearchInput] = useState("");
  const [itemTemplateSearchKeyword, setItemTemplateSearchKeyword] = useState("");
  const [itemCatalogPage, setItemCatalogPage] = useState(1);
  const [itemCatalogPageSize, setItemCatalogPageSize] = useState(20);
  const [itemTemplatePage, setItemTemplatePage] = useState(1);
  const [itemTemplatePageSize, setItemTemplatePageSize] = useState(20);
  const [intentForm] = Form.useForm();
  const [slotForm] = Form.useForm();
  const [bindingForm] = Form.useForm();
  const [itemForm] = Form.useForm();
  const [retrievalStrategyForm] = Form.useForm();

  const serviceIntentsQuery = useQuery({
    queryKey: ["service-config", "intents", currentHotel?.code],
    queryFn: fetchServiceIntents,
  });
  const slotsQuery = useQuery({
    queryKey: ["service-config", "slots", currentHotel?.code],
    queryFn: fetchSlotDefinitions,
  });
  const bindingsQuery = useQuery({
    queryKey: ["service-config", "bindings", currentHotel?.code],
    queryFn: () => fetchIntentSlotBindings(),
  });
  const itemsQuery = useQuery({
    queryKey: ["service-config", "items", currentHotel?.code],
    queryFn: fetchItemCatalog,
  });
  const retrievalStrategyQuery = useQuery({
    queryKey: ["service-config", "retrieval-strategy", currentHotel?.code],
    queryFn: fetchRetrievalStrategyConfig,
  });
  const itemTemplateQuery = useQuery({
    queryKey: ["service-config", "item-template", ITEM_CATALOG_TEMPLATE_CODE],
    queryFn: () => fetchItemCatalogTemplate(ITEM_CATALOG_TEMPLATE_CODE),
    enabled: isItemCatalogPage,
  });
  const industryPresetQuery = useQuery({
    queryKey: ["service-config", "industry-preset", HOTEL_INDUSTRY_CODE, currentHotel?.code],
    queryFn: () => fetchIndustryPreset(HOTEL_INDUSTRY_CODE),
  });

  const refreshData = async () => {
    await queryClient.invalidateQueries({ queryKey: ["service-config"] });
  };

  const saveIntentMutation = useMutation({
    mutationFn: ({ id, payload }: { id?: string; payload: ServiceIntentPayload }) =>
      id ? updateServiceIntent(id, payload) : createServiceIntent(payload),
    onSuccess: async () => {
      messageApi.success(activeIntent ? "服务意图已更新" : "服务意图已创建");
      setIntentOpen(false);
      setActiveIntent(null);
      intentForm.resetFields();
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "保存服务意图失败"));
    },
  });

  const deleteIntentMutation = useMutation({
    mutationFn: deleteServiceIntent,
    onSuccess: async () => {
      messageApi.success("服务意图已删除");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "删除服务意图失败"));
    },
  });

  const deleteIntentBatchMutation = useMutation({
    mutationFn: async (intentIds: string[]) => {
      const settled = await Promise.allSettled(
        intentIds.map(async (intentId) => {
          await deleteServiceIntent(intentId);
          return intentId;
        })
      );
      const failures = settled.flatMap((result, index) => {
        if (result.status === "fulfilled") {
          return [];
        }
        return [{
          id: intentIds[index],
          reason: getErrorMessage(result.reason, "删除失败"),
        }];
      });
      return {
        successCount: intentIds.length - failures.length,
        failureCount: failures.length,
        failures,
      };
    },
    onSuccess: async (data) => {
      if (data.failureCount > 0) {
        messageApi.warning(`批量删除完成：成功 ${data.successCount} 条，失败 ${data.failureCount} 条`);
      } else {
        messageApi.success(`已删除 ${data.successCount} 条服务意图`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }

      setSelectedServiceIntentIds(data.failures.map((item) => item.id));
      await refreshData();
    },
  });

  const saveSlotMutation = useMutation({
    mutationFn: ({ id, payload }: { id?: string; payload: SlotDefinitionPayload }) =>
      id ? updateSlotDefinition(id, payload) : createSlotDefinition(payload),
    onSuccess: async () => {
      messageApi.success(activeSlot ? "槽位模板已更新" : "槽位模板已创建");
      setSlotOpen(false);
      setActiveSlot(null);
      slotForm.resetFields();
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "保存槽位模板失败"));
    },
  });

  const deleteSlotMutation = useMutation({
    mutationFn: deleteSlotDefinition,
    onSuccess: async () => {
      messageApi.success("槽位模板已删除");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "删除槽位模板失败"));
    },
  });

  const deleteSlotBatchMutation = useMutation({
    mutationFn: async (slotIds: string[]) => {
      const settled = await Promise.allSettled(
        slotIds.map(async (slotId) => {
          await deleteSlotDefinition(slotId);
          return slotId;
        })
      );
      const failures = settled.flatMap((result, index) => {
        if (result.status === "fulfilled") {
          return [];
        }
        return [{
          id: slotIds[index],
          reason: getErrorMessage(result.reason, "删除失败"),
        }];
      });
      return {
        successCount: slotIds.length - failures.length,
        failureCount: failures.length,
        failures,
      };
    },
    onSuccess: async (data) => {
      if (data.failureCount > 0) {
        messageApi.warning(`批量删除完成：成功 ${data.successCount} 条，失败 ${data.failureCount} 条`);
      } else {
        messageApi.success(`已删除 ${data.successCount} 条槽位模板`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }

      setSelectedSlotIds(data.failures.map((item) => item.id));
      await refreshData();
    },
  });

  const saveBindingMutation = useMutation({
    mutationFn: ({ id, payload }: { id?: string; payload: IntentSlotBindingPayload }) =>
      id ? updateIntentSlotBinding(id, payload) : createIntentSlotBinding(payload),
    onSuccess: async () => {
      messageApi.success(activeBinding ? "槽位绑定已更新" : "槽位绑定已创建");
      setBindingOpen(false);
      setActiveBinding(null);
      bindingForm.resetFields();
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "保存槽位绑定失败"));
    },
  });

  const deleteBindingMutation = useMutation({
    mutationFn: deleteIntentSlotBinding,
    onSuccess: async () => {
      messageApi.success("槽位绑定已删除");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "删除槽位绑定失败"));
    },
  });

  const deleteBindingBatchMutation = useMutation({
    mutationFn: async (bindingIds: string[]) => {
      const settled = await Promise.allSettled(
        bindingIds.map(async (bindingId) => {
          await deleteIntentSlotBinding(bindingId);
          return bindingId;
        })
      );
      const failures = settled.flatMap((result, index) => {
        if (result.status === "fulfilled") {
          return [];
        }
        return [{
          id: bindingIds[index],
          reason: getErrorMessage(result.reason, "删除失败"),
        }];
      });
      return {
        successCount: bindingIds.length - failures.length,
        failureCount: failures.length,
        failures,
      };
    },
    onSuccess: async (data) => {
      if (data.failureCount > 0) {
        messageApi.warning(`批量删除完成：成功 ${data.successCount} 条，失败 ${data.failureCount} 条`);
      } else {
        messageApi.success(`已删除 ${data.successCount} 条槽位绑定`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }

      setSelectedBindingIds(data.failures.map((item) => item.id));
      await refreshData();
    },
  });

  const saveItemMutation = useMutation({
    mutationFn: ({ id, payload }: { id?: string; payload: ItemCatalogPayload }) =>
      id ? updateItemCatalogItem(id, payload) : createItemCatalogItem(payload),
    onSuccess: async () => {
      messageApi.success(activeItem ? "物品已更新" : "物品已创建");
      setItemOpen(false);
      setActiveItem(null);
      itemForm.resetFields();
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "保存物品失败"));
    },
  });

  const deleteItemMutation = useMutation({
    mutationFn: deleteItemCatalogItem,
    onSuccess: async () => {
      messageApi.success("物品已删除");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "删除物品失败"));
    },
  });

  const deleteItemBatchMutation = useMutation({
    mutationFn: async (itemIds: string[]) => {
      const settled = await Promise.allSettled(
        itemIds.map(async (itemId) => {
          await deleteItemCatalogItem(itemId);
          return itemId;
        })
      );
      const failures = settled.flatMap((result, index) => {
        if (result.status === "fulfilled") {
          return [];
        }
        return [{
          id: itemIds[index],
          reason: getErrorMessage(result.reason, "删除失败"),
        }];
      });
      return {
        successCount: itemIds.length - failures.length,
        failureCount: failures.length,
        failures,
      };
    },
    onSuccess: async (data) => {
      if (data.failureCount > 0) {
        messageApi.warning(`批量删除完成：成功 ${data.successCount} 条，失败 ${data.failureCount} 条`);
      } else {
        messageApi.success(`已删除 ${data.successCount} 条物品`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }

      setSelectedItemIds(data.failures.map((item) => item.id));
      await refreshData();
    },
  });
  const applyItemTemplateMutation = useMutation({
    mutationFn: () => applyItemCatalogTemplate(ITEM_CATALOG_TEMPLATE_CODE),
    onSuccess: async (result) => {
      messageApi.success(
        `模板已采用：共 ${result.applied_count} 条，新增 ${result.created_count} 条，更新 ${result.updated_count} 条`
      );
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "应用物品模板失败"));
    },
  });
  const importItemCatalogMutation = useMutation({
    mutationFn: (file: File) => importItemCatalog(file),
    onSuccess: async (result) => {
      messageApi.success(`导入完成：成功 ${result.success_count} 条，失败 ${result.failure_count} 条`);
      if (result.failure_count > 0 && result.errors.length > 0) {
        const previewErrors = result.errors.slice(0, 8);
        Modal.warning({
          title: "部分行导入失败",
          content: (
            <Space direction="vertical" size={4}>
              {previewErrors.map((item) => (
                <Typography.Text key={`${item.row_number}-${item.message}`} type="secondary">
                  第 {item.row_number} 行：{item.message}
                </Typography.Text>
              ))}
              {result.errors.length > previewErrors.length ? (
                <Typography.Text type="secondary">
                  其余 {result.errors.length - previewErrors.length} 条错误请修正后重新导入。
                </Typography.Text>
              ) : null}
            </Space>
          ),
          width: 620,
        });
      }
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "导入物品失败"));
    },
  });

  const saveRetrievalStrategyMutation = useMutation({
    mutationFn: (payload: RetrievalStrategyConfigPayload) => updateRetrievalStrategyConfig(payload),
    onSuccess: async () => {
      messageApi.success("检索策略已保存");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "保存检索策略失败"));
    },
  });
  const applyIndustryPresetMutation = useMutation({
    mutationFn: (payload: IndustryPresetApplyIntentSelectionPayload[]) =>
      applyIndustryPreset(HOTEL_INDUSTRY_CODE, { intents: payload }),
    onSuccess: async (result) => {
      messageApi.success(
        `模板已应用：意图 ${result.applied_intent_count} 个，槽位绑定新增 ${result.created_binding_count} 个`
      );
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "应用行业模板失败"));
    },
  });

  const serviceIntentMap = useMemo(
    () => new Map((serviceIntentsQuery.data?.items ?? []).map((item) => [item.id, item])),
    [serviceIntentsQuery.data?.items]
  );
  const slotMap = useMemo(
    () => new Map((slotsQuery.data?.items ?? []).map((item) => [item.id, item])),
    [slotsQuery.data?.items]
  );
  const serviceIntentItems = serviceIntentsQuery.data?.items ?? [];
  const slotItems = slotsQuery.data?.items ?? [];
  const bindingItems = bindingsQuery.data?.items ?? [];
  const itemCatalogItems = itemsQuery.data?.items ?? [];

  useEffect(() => {
    const validIds = new Set(serviceIntentItems.map((item) => item.id));
    setSelectedServiceIntentIds((prev) => prev.filter((id) => validIds.has(id)));
  }, [serviceIntentItems]);

  useEffect(() => {
    const validIds = new Set(slotItems.map((item) => item.id));
    setSelectedSlotIds((prev) => prev.filter((id) => validIds.has(id)));
  }, [slotItems]);

  useEffect(() => {
    const validIds = new Set(bindingItems.map((item) => item.id));
    setSelectedBindingIds((prev) => prev.filter((id) => validIds.has(id)));
  }, [bindingItems]);

  useEffect(() => {
    const validIds = new Set(itemCatalogItems.map((item) => item.id));
    setSelectedItemIds((prev) => prev.filter((id) => validIds.has(id)));
  }, [itemCatalogItems]);

  useEffect(() => {
    if (!retrievalStrategyQuery.data) {
      return;
    }

    const config = retrievalStrategyQuery.data;
    retrievalStrategyForm.setFieldsValue({
      focus_guard_enabled: config.focus_guard_enabled,
      existence_consistency_guard_enabled: config.existence_consistency_guard_enabled,
      object_alias_groups_json: prettyJson(config.object_alias_groups),
      object_group_labels_json: prettyJson(config.object_group_labels),
      object_query_expansion_templates_json: prettyJson(config.object_query_expansion_templates),
      service_slot_follow_up_templates_json: prettyJson(config.service_slot_follow_up_templates),
      service_slot_clarify_templates_json: prettyJson(config.service_slot_clarify_templates),
      existence_query_markers: (config.existence_query_markers ?? []).join("\n"),
      existence_negative_prefixes: (config.existence_negative_prefixes ?? []).join("\n"),
      existence_positive_prefixes: (config.existence_positive_prefixes ?? []).join("\n"),
      existence_positive_hints: (config.existence_positive_hints ?? []).join("\n"),
    });
  }, [retrievalStrategyForm, retrievalStrategyQuery.data]);

  useEffect(() => {
    if (!industryPresetQuery.data) {
      return;
    }
    setIndustryPresetSelections(buildPresetSelectionState(industryPresetQuery.data.intents));
  }, [industryPresetQuery.data, currentHotel?.code]);

  const intentColumns = useMemo(
    () => [
      { title: "服务名称", dataIndex: "intent_name" },
      {
        title: "编码",
        dataIndex: "intent_code",
        render: (value: string) => (
          <Typography.Text type="secondary" style={{ fontSize: 12 }}>
            {value}
          </Typography.Text>
        ),
      },
      { title: "优先级", dataIndex: "priority" },
      {
        title: "动作类型",
        dataIndex: "action_type",
        render: (value: string) => actionTypeLabels[value] ?? value,
      },
      {
        title: "生效信息",
        key: "validity_summary",
        render: (_: unknown, record: ServiceIntentRecord) => {
          const validityLabel = validityTypeLabels[record.validity_type] ?? record.validity_type;
          if (record.validity_type === "permanent") {
            return validityLabel;
          }

          if (record.validity_type === "cycle_time") {
            return `${validityLabel}（${formatCycleValiditySummary(record.valid_from, record.valid_to)}）`;
          }

          const fromLabel = record.valid_from ? formatDateTime(record.valid_from) : "未设置开始";
          const toLabel = record.valid_to ? formatDateTime(record.valid_to) : "未设置结束";
          return `${validityLabel}（${fromLabel} ~ ${toLabel}）`;
        },
      },
      {
        title: "工单ID",
        dataIndex: "work_order_type_id",
        render: (value: string | null) =>
          value ? (
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              {value}
            </Typography.Text>
          ) : (
            "-"
          ),
      },
      {
        title: "扩展配置",
        key: "extra_config",
        render: (_: unknown, record: ServiceIntentRecord) => {
          const pieces: string[] = [];
          if (record.manual_transfer_round) {
            pieces.push(`第${record.manual_transfer_round}次转人工`);
          }
          if (record.transfer_target_name) {
            pieces.push(`号码名称：${record.transfer_target_name}`);
          }
          if (record.transfer_target_number) {
            pieces.push(`号码：${record.transfer_target_number}`);
          }
          if ((record.execution_windows ?? []).length > 0) {
            pieces.push(`时段策略：${record.execution_windows.map(formatExecutionWindowSummary).join("；")}`);
          }

          if (!pieces.length) {
            return "-";
          }

          const summary = pieces.join("；");
          return (
            <Typography.Text type="secondary" style={{ fontSize: 12 }}>
              {summary}
            </Typography.Text>
          );
        },
      },
      {
        title: "示例语句",
        dataIndex: "example_utterances",
        render: (values: string[]) => (
          <Space wrap>
            {values.slice(0, 3).map((value) => (
              <Tag key={value}>{value}</Tag>
            ))}
          </Space>
        ),
      },
      {
        title: "状态",
        dataIndex: "is_enabled",
        render: (value: boolean) => (
          <Tag color={value ? "green" : "default"}>{value ? "启用" : "停用"}</Tag>
        ),
      },
      {
        title: "操作",
        key: "actions",
        render: (_: unknown, record: ServiceIntentRecord) => (
          <Space wrap>
            <Button
              type="link"
              onClick={() => {
                setActiveIntent(record);
                intentForm.setFieldsValue({
                  intent_code: record.intent_code,
                  intent_name: record.intent_name,
                  description: record.description ?? undefined,
                  example_utterances: record.example_utterances.join("\n"),
                  priority: record.priority,
                  confirmation_template: record.confirmation_template,
                  completion_template: record.completion_template,
                  more_help_template: record.more_help_template,
                  cancel_template: record.cancel_template,
                  action_type: record.action_type,
                  manual_transfer_round: record.manual_transfer_round ?? undefined,
                  transfer_target_name: record.transfer_target_name ?? undefined,
                  transfer_target_number: record.transfer_target_number ?? undefined,
                  work_order_type_id: record.work_order_type_id ?? undefined,
                  validity_type: record.validity_type,
                  valid_from:
                    record.validity_type === "fixed_time"
                      ? formatDateTimeForInput(record.valid_from)
                      : undefined,
                  valid_to:
                    record.validity_type === "fixed_time"
                      ? formatDateTimeForInput(record.valid_to)
                      : undefined,
                  cycle_start_date:
                    record.validity_type === "cycle_time" ? formatDateForInput(record.valid_from) : undefined,
                  cycle_end_date:
                    record.validity_type === "cycle_time" ? formatDateForInput(record.valid_to) : undefined,
                  cycle_start_time:
                    record.validity_type === "cycle_time" ? formatTimeForInput(record.valid_from) : undefined,
                  cycle_end_time:
                    record.validity_type === "cycle_time" ? formatTimeForInput(record.valid_to) : undefined,
                  execution_windows: (record.execution_windows ?? []).map((window) => ({
                    rule_name: window.rule_name ?? undefined,
                    mode: window.mode,
                    weekdays: normalizeWeekdays(window.weekdays),
                    start_time: window.start_time ?? undefined,
                    end_time: window.end_time ?? undefined,
                    priority: window.priority ?? 100,
                    is_enabled: window.is_enabled ?? true,
                  })),
                  is_enabled: record.is_enabled,
                });
                setIntentOpen(true);
              }}
            >
              编辑
            </Button>
            <Popconfirm
              title="确认删除该服务意图及其槽位绑定？"
              onConfirm={() => deleteIntentMutation.mutate(record.id)}
            >
              <Button danger type="link">
                删除
              </Button>
            </Popconfirm>
          </Space>
        ),
      },
    ],
    [deleteIntentMutation, intentForm]
  );

  const slotColumns = useMemo(
    () => [
      { title: "槽位名称", dataIndex: "slot_name" },
      { title: "槽位 Key", dataIndex: "slot_key" },
      {
        title: "类型",
        dataIndex: "slot_type",
        render: (value: keyof typeof slotTypeLabels) => slotTypeLabels[value],
      },
      {
        title: "多值",
        dataIndex: "is_multi_value",
        render: (value: boolean) => (value ? "是" : "否"),
      },
      {
        title: "枚举值",
        dataIndex: "enum_options",
        render: (values: string[]) => (
          <Space wrap>
            {values.map((value) => (
              <Tag key={value}>{value}</Tag>
            ))}
          </Space>
        ),
      },
      {
        title: "状态",
        dataIndex: "is_enabled",
        render: (value: boolean) => (
          <Tag color={value ? "green" : "default"}>{value ? "启用" : "停用"}</Tag>
        ),
      },
      {
        title: "操作",
        key: "actions",
        render: (_: unknown, record: SlotDefinitionRecord) => (
          <Space wrap>
            <Button
              type="link"
              onClick={() => {
                setActiveSlot(record);
                slotForm.setFieldsValue({
                  slot_key: record.slot_key,
                  slot_name: record.slot_name,
                  slot_type: record.slot_type,
                  is_multi_value: record.is_multi_value,
                  default_value: record.default_value ?? undefined,
                  enum_options: record.enum_options.join("\n"),
                  allow_llm_guess: record.allow_llm_guess,
                  validation_rules: record.validation_rules.join("\n"),
                  follow_up_prompt: record.follow_up_prompt,
                  clarify_prompt: record.clarify_prompt,
                  confirm_label: record.confirm_label,
                  is_enabled: record.is_enabled,
                });
                setSlotOpen(true);
              }}
            >
              编辑
            </Button>
            <Popconfirm
              title="确认删除该槽位模板及其绑定？"
              onConfirm={() => deleteSlotMutation.mutate(record.id)}
            >
              <Button danger type="link">
                删除
              </Button>
            </Popconfirm>
          </Space>
        ),
      },
    ],
    [deleteSlotMutation, slotForm]
  );

  const openBindingEditor = (record: IntentSlotBindingRecord) => {
    setActiveBinding(record);
    bindingForm.setFieldsValue({
      service_intent_id: record.service_intent_id,
      slot_id: record.slot_id,
      display_order: record.display_order,
      is_required: record.is_required,
      override_default_value: record.override_default_value ?? undefined,
      override_follow_up_prompt: record.override_follow_up_prompt ?? undefined,
      override_clarify_prompt: record.override_clarify_prompt ?? undefined,
      override_validation_rules: record.override_validation_rules.join("\n"),
      is_enabled: record.is_enabled,
    });
    setBindingOpen(true);
  };

  const bindingGroups = useMemo(() => {
    const groups = new Map<
      string,
      {
        serviceIntentId: string;
        serviceIntentName: string;
        serviceIntentCode: string;
        bindings: IntentSlotBindingRecord[];
      }
    >();

    for (const binding of bindingItems) {
      const intent = serviceIntentMap.get(binding.service_intent_id);
      const serviceIntentId = binding.service_intent_id;
      const serviceIntentName = intent?.intent_name ?? "未命名服务";
      const serviceIntentCode = intent?.intent_code ?? serviceIntentId;
      const existing = groups.get(serviceIntentId);
      if (!existing) {
        groups.set(serviceIntentId, {
          serviceIntentId,
          serviceIntentName,
          serviceIntentCode,
          bindings: [binding],
        });
        continue;
      }
      existing.bindings.push(binding);
    }

    return Array.from(groups.values())
      .map((group) => ({
        ...group,
        bindings: [...group.bindings].sort((a, b) => a.display_order - b.display_order),
      }))
      .sort((a, b) => a.serviceIntentName.localeCompare(b.serviceIntentName, "zh-CN"));
  }, [bindingItems, serviceIntentMap]);

  const bindingBaseColumns = useMemo(
    () => [
      {
        title: "槽位",
        dataIndex: "slot_id",
        render: (value: string) => slotMap.get(value)?.slot_name ?? value,
      },
      { title: "顺序", dataIndex: "display_order", width: 86 },
      {
        title: "必填",
        dataIndex: "is_required",
        width: 72,
        render: (value: boolean) => (value ? "是" : "否"),
      },
      {
        title: "覆盖配置",
        key: "override",
        width: 96,
        render: (_: unknown, record: IntentSlotBindingRecord) => {
          const overrideCount = [
            record.override_default_value,
            record.override_follow_up_prompt,
            record.override_clarify_prompt,
            ...record.override_validation_rules,
          ].filter(Boolean).length;
          return overrideCount > 0 ? `${overrideCount} 项` : "无";
        },
      },
      {
        title: "状态",
        dataIndex: "is_enabled",
        width: 92,
        render: (value: boolean) => (
          <Tag color={value ? "green" : "default"}>{value ? "启用" : "停用"}</Tag>
        ),
      },
      {
        title: "操作",
        key: "actions",
        width: 132,
        render: (_: unknown, record: IntentSlotBindingRecord) => (
          <Space wrap>
            <Button type="link" onClick={() => openBindingEditor(record)}>
              编辑
            </Button>
            <Popconfirm
              title="确认删除该槽位绑定？"
              onConfirm={() => deleteBindingMutation.mutate(record.id)}
            >
              <Button danger type="link">
                删除
              </Button>
            </Popconfirm>
          </Space>
        ),
      },
    ],
    [deleteBindingMutation, slotMap]
  );

  const bindingColumns = useMemo(
    () => [
      {
        title: "服务意图",
        dataIndex: "service_intent_id",
        render: (value: string) => serviceIntentMap.get(value)?.intent_name ?? value,
      },
      ...bindingBaseColumns,
    ],
    [bindingBaseColumns, serviceIntentMap]
  );

  const itemColumns = useMemo(
    () => [
      { title: "物品名称", dataIndex: "item_name" },
      {
        title: "别称",
        dataIndex: "aliases",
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
        title: "数量策略",
        key: "quantity",
        render: (_: unknown, record: ItemCatalogRecord) =>
          `默认 ${record.default_quantity} / 最大 ${record.max_quantity}`,
      },
      {
        title: "引导话术",
        dataIndex: "guide_script",
        ellipsis: true,
        render: (value: string | null) => value || "-",
      },
      {
        title: "可选值",
        dataIndex: "option_values",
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
        title: "可选值话术",
        key: "option_prompt",
        ellipsis: true,
        render: (_: unknown, record: ItemCatalogRecord) => renderItemOptionPromptPreview(record),
      },
      {
        title: "状态",
        dataIndex: "is_enabled",
        render: (value: boolean) => (
          <Tag color={value ? "green" : "default"}>{value ? "启用" : "停用"}</Tag>
        ),
      },
      {
        title: "操作",
        key: "actions",
        render: (_: unknown, record: ItemCatalogRecord) => (
          <Space wrap>
            <Button
              type="link"
              onClick={() => {
                setActiveItem(record);
                itemForm.setFieldsValue({
                  item_name: record.item_name,
                  aliases: record.aliases.join("\n"),
                  guide_script: record.guide_script ?? undefined,
                  guide_trigger_mode: record.guide_trigger_mode ?? "first_hit_always",
                  option_values: (record.option_values ?? []).join("\n"),
                  option_prompt: record.option_prompt ?? undefined,
                  default_quantity: record.default_quantity,
                  max_quantity: record.max_quantity,
                  over_limit_script: record.over_limit_script,
                  out_of_stock_script: record.out_of_stock_script,
                  is_enabled: record.is_enabled,
                });
                setItemOpen(true);
              }}
            >
              编辑
            </Button>
            <Popconfirm
              title="确认删除该物品？"
              onConfirm={() => deleteItemMutation.mutate(record.id)}
            >
              <Button danger type="link">
                删除
              </Button>
            </Popconfirm>
          </Space>
        ),
      },
    ],
    [deleteItemMutation, itemForm]
  );

  const itemTemplateColumns = useMemo(
    () => [
      { title: "物品名称", dataIndex: "item_name" },
      {
        title: "默认/最大",
        key: "quantity",
        render: (_: unknown, record: ItemCatalogTemplateRecord["items"][number]) =>
          `${record.default_quantity} / ${record.max_quantity}`,
      },
      {
        title: "可选值",
        dataIndex: "option_values",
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
        title: "状态",
        dataIndex: "is_enabled",
        render: (value: boolean) => (
          <Tag color={value ? "green" : "default"}>{value ? "启用" : "停用"}</Tag>
        ),
      },
    ],
    []
  );

  const filteredServiceIntentItems = useMemo(() => {
    if (!serviceIntentSearchKeyword.trim()) {
      return serviceIntentItems;
    }
    return serviceIntentItems.filter((item) => serviceIntentMatchesKeyword(item, serviceIntentSearchKeyword));
  }, [serviceIntentItems, serviceIntentSearchKeyword]);

  const filteredSlotItems = useMemo(() => {
    if (!slotSearchKeyword.trim()) {
      return slotItems;
    }
    return slotItems.filter((item) => slotMatchesKeyword(item, slotSearchKeyword));
  }, [slotItems, slotSearchKeyword]);

  const filteredBindingItems = useMemo(() => {
    const normalizedKeyword = bindingSearchKeyword.trim().toLocaleLowerCase("zh-CN");
    if (!normalizedKeyword) {
      return bindingItems;
    }

    return bindingItems.filter((item) => {
      const intent = serviceIntentMap.get(item.service_intent_id);
      const slot = slotMap.get(item.slot_id);
      const candidates = [
        intent?.intent_name ?? "",
        intent?.intent_code ?? "",
        slot?.slot_name ?? "",
        slot?.slot_key ?? "",
        item.override_default_value ?? "",
        item.override_follow_up_prompt ?? "",
        item.override_clarify_prompt ?? "",
        ...item.override_validation_rules,
      ];
      return candidates.some((value) => includesSearchKeyword(value, normalizedKeyword));
    });
  }, [bindingItems, bindingSearchKeyword, serviceIntentMap, slotMap]);

  const filteredBindingGroups = useMemo(() => {
    if (!bindingSearchKeyword.trim()) {
      return bindingGroups;
    }

    const filteredIds = new Set(filteredBindingItems.map((item) => item.id));
    return bindingGroups
      .map((group) => ({
        ...group,
        bindings: group.bindings.filter((binding) => filteredIds.has(binding.id)),
      }))
      .filter((group) => group.bindings.length > 0);
  }, [bindingGroups, filteredBindingItems, bindingSearchKeyword]);

  const paginatedBindingGroups = useMemo(() => {
    const start = (bindingPage - 1) * bindingPageSize;
    const end = start + bindingPageSize;
    return filteredBindingGroups.slice(start, end);
  }, [filteredBindingGroups, bindingPage, bindingPageSize]);

  const filteredItemCatalogItems = useMemo(() => {
    if (!itemCatalogSearchKeyword.trim()) {
      return itemCatalogItems;
    }
    return itemCatalogItems.filter((item) => itemMatchesKeyword(item, itemCatalogSearchKeyword));
  }, [itemCatalogItems, itemCatalogSearchKeyword]);

  const filteredItemTemplateItems = useMemo(() => {
    const items = itemTemplateQuery.data?.items ?? [];
    if (!itemTemplateSearchKeyword.trim()) {
      return items;
    }
    return items.filter((item) => itemMatchesKeyword(item, itemTemplateSearchKeyword));
  }, [itemTemplateQuery.data?.items, itemTemplateSearchKeyword]);

  const handleSearchItemCatalog = () => {
    setItemCatalogSearchKeyword(itemCatalogSearchInput.trim());
    setItemCatalogPage(1);
  };

  const handleSearchServiceIntent = () => {
    setServiceIntentSearchKeyword(serviceIntentSearchInput.trim());
    setServiceIntentPage(1);
  };

  const handleResetServiceIntentSearch = () => {
    setServiceIntentSearchInput("");
    setServiceIntentSearchKeyword("");
    setServiceIntentPage(1);
  };

  const handleSearchSlot = () => {
    setSlotSearchKeyword(slotSearchInput.trim());
    setSlotPage(1);
  };

  const handleResetSlotSearch = () => {
    setSlotSearchInput("");
    setSlotSearchKeyword("");
    setSlotPage(1);
  };

  const handleSearchBinding = () => {
    setBindingSearchKeyword(bindingSearchInput.trim());
    setBindingPage(1);
  };

  const handleResetBindingSearch = () => {
    setBindingSearchInput("");
    setBindingSearchKeyword("");
    setBindingPage(1);
  };

  const handleResetItemCatalogSearch = () => {
    setItemCatalogSearchInput("");
    setItemCatalogSearchKeyword("");
    setItemCatalogPage(1);
  };

  const handleSearchItemTemplate = () => {
    setItemTemplateSearchKeyword(itemTemplateSearchInput.trim());
    setItemTemplatePage(1);
  };

  const handleResetItemTemplateSearch = () => {
    setItemTemplateSearchInput("");
    setItemTemplateSearchKeyword("");
    setItemTemplatePage(1);
  };

  const serviceIntentRowSelection = {
    selectedRowKeys: selectedServiceIntentIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedServiceIntentIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const slotRowSelection = {
    selectedRowKeys: selectedSlotIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedSlotIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const bindingRowSelection = {
    selectedRowKeys: selectedBindingIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedBindingIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const itemRowSelection = {
    selectedRowKeys: selectedItemIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedItemIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const handleSelectAllServiceIntents = () => {
    setSelectedServiceIntentIds(filteredServiceIntentItems.map((item) => item.id));
  };

  const handleDeleteSelectedServiceIntents = () => {
    if (!selectedServiceIntentIds.length) {
      messageApi.warning("请先选择需要删除的服务意图");
      return;
    }

    deleteIntentBatchMutation.mutate(selectedServiceIntentIds);
  };

  const handleDeleteAllServiceIntents = () => {
    if (!filteredServiceIntentItems.length) {
      messageApi.warning("当前没有可删除的服务意图");
      return;
    }

    deleteIntentBatchMutation.mutate(filteredServiceIntentItems.map((item) => item.id));
  };

  const handleSelectAllSlots = () => {
    setSelectedSlotIds(filteredSlotItems.map((item) => item.id));
  };

  const handleDeleteSelectedSlots = () => {
    if (!selectedSlotIds.length) {
      messageApi.warning("请先选择需要删除的槽位模板");
      return;
    }

    deleteSlotBatchMutation.mutate(selectedSlotIds);
  };

  const handleDeleteAllSlots = () => {
    if (!filteredSlotItems.length) {
      messageApi.warning("当前没有可删除的槽位模板");
      return;
    }

    deleteSlotBatchMutation.mutate(filteredSlotItems.map((item) => item.id));
  };

  const handleSelectAllBindings = () => {
    setSelectedBindingIds(filteredBindingItems.map((item) => item.id));
  };

  const handleDeleteSelectedBindings = () => {
    if (!selectedBindingIds.length) {
      messageApi.warning("请先选择需要删除的槽位绑定");
      return;
    }

    deleteBindingBatchMutation.mutate(selectedBindingIds);
  };

  const handleDeleteAllBindings = () => {
    if (!filteredBindingItems.length) {
      messageApi.warning("当前没有可删除的槽位绑定");
      return;
    }

    deleteBindingBatchMutation.mutate(filteredBindingItems.map((item) => item.id));
  };

  const handleBindingGroupSelectionChange = (
    groupBindings: IntentSlotBindingRecord[],
    selectedRowKeys: Array<string | number | bigint>
  ) => {
    const groupIds = groupBindings.map((item) => item.id);
    const selectedIdSet = new Set(selectedRowKeys.map((item) => String(item)));
    const groupIdSet = new Set(groupIds);

    setSelectedBindingIds((prev) => {
      const preserved = prev.filter((id) => !groupIdSet.has(id));
      const selectedInGroup = groupIds.filter((id) => selectedIdSet.has(id));
      return [...preserved, ...selectedInGroup];
    });
  };

  const handleSelectAllItems = () => {
    setSelectedItemIds(filteredItemCatalogItems.map((item) => item.id));
  };

  const handleDeleteSelectedItems = () => {
    if (!selectedItemIds.length) {
      messageApi.warning("请先选择需要删除的物品");
      return;
    }

    deleteItemBatchMutation.mutate(selectedItemIds);
  };

  const handleDeleteAllItems = () => {
    if (!filteredItemCatalogItems.length) {
      messageApi.warning("当前没有可删除的物品");
      return;
    }

    deleteItemBatchMutation.mutate(filteredItemCatalogItems.map((item) => item.id));
  };

  const handleSaveIntent = async () => {
    const values = await intentForm.validateFields();
    const executionWindows: ServiceExecutionWindow[] = (
      Array.isArray(values.execution_windows) ? values.execution_windows : []
    )
      .map((window: Record<string, unknown>) => {
        const modeRaw = typeof window.mode === "string" ? window.mode.trim() : "";
        const mode = modeRaw === "manual_transfer" ? "manual_transfer" : "collect_and_execute";
        const ruleNameRaw = typeof window.rule_name === "string" ? window.rule_name.trim() : "";
        const startTimeRaw = typeof window.start_time === "string" ? window.start_time.trim() : "";
        const endTimeRaw = typeof window.end_time === "string" ? window.end_time.trim() : "";
        const parsedPriority = Number(window.priority);
        return {
          rule_name: ruleNameRaw || null,
          mode,
          weekdays: normalizeWeekdays(window.weekdays),
          start_time: startTimeRaw || null,
          end_time: endTimeRaw || null,
          priority: Number.isFinite(parsedPriority) ? parsedPriority : 100,
          is_enabled: window.is_enabled !== false,
        };
      })
      .sort((a: ServiceExecutionWindow, b: ServiceExecutionWindow) => a.priority - b.priority);

    let validFrom: string | null = null;
    let validTo: string | null = null;
    if (values.validity_type === "fixed_time") {
      validFrom = values.valid_from ?? null;
      validTo = values.valid_to ?? null;
    } else if (values.validity_type === "cycle_time") {
      validFrom = composeDateTimeLocal(values.cycle_start_date, values.cycle_start_time);
      validTo = composeDateTimeLocal(values.cycle_end_date, values.cycle_end_time);
    }

    const payload: ServiceIntentPayload = {
      intent_code: values.intent_code,
      intent_name: values.intent_name,
      description: normalizeOptionalText(values.description),
      example_utterances: splitLines(values.example_utterances),
      priority: values.priority,
      confirmation_template: values.confirmation_template,
      completion_template: values.completion_template,
      more_help_template: values.more_help_template,
      cancel_template: values.cancel_template,
      action_type: values.action_type,
      manual_transfer_round: values.manual_transfer_round ?? null,
      transfer_target_name: normalizeOptionalText(values.transfer_target_name),
      transfer_target_number: normalizeOptionalText(values.transfer_target_number),
      work_order_type_id: normalizeOptionalText(values.work_order_type_id),
      validity_type: values.validity_type,
      valid_from: validFrom,
      valid_to: validTo,
      execution_windows: executionWindows,
      is_enabled: values.is_enabled,
    };
    saveIntentMutation.mutate({ id: activeIntent?.id, payload });
  };

  const handleSaveSlot = async () => {
    const values = await slotForm.validateFields();
    const payload: SlotDefinitionPayload = {
      slot_key: values.slot_key,
      slot_name: values.slot_name,
      slot_type: values.slot_type,
      is_multi_value: values.is_multi_value,
      default_value: values.default_value ?? null,
      enum_options: splitLines(values.enum_options),
      allow_llm_guess: values.allow_llm_guess,
      validation_rules: splitLines(values.validation_rules),
      follow_up_prompt: values.follow_up_prompt,
      clarify_prompt: values.clarify_prompt,
      confirm_label: values.confirm_label,
      is_enabled: values.is_enabled,
    };
    saveSlotMutation.mutate({ id: activeSlot?.id, payload });
  };

  const handleSaveBinding = async () => {
    const values = await bindingForm.validateFields();
    const payload: IntentSlotBindingPayload = {
      service_intent_id: values.service_intent_id,
      slot_id: values.slot_id,
      display_order: values.display_order,
      is_required: values.is_required,
      override_default_value: values.override_default_value ?? null,
      override_follow_up_prompt: values.override_follow_up_prompt ?? null,
      override_clarify_prompt: values.override_clarify_prompt ?? null,
      override_validation_rules: splitLines(values.override_validation_rules),
      is_enabled: values.is_enabled,
    };
    saveBindingMutation.mutate({ id: activeBinding?.id, payload });
  };

  const handleSaveItem = async () => {
    const values = await itemForm.validateFields();
    const optionValues = splitLines(values.option_values);
    const payload: ItemCatalogPayload = {
      item_name: values.item_name,
      aliases: splitLines(values.aliases),
      guide_script: normalizeOptionalText(values.guide_script),
      guide_trigger_mode: values.guide_trigger_mode ?? "first_hit_always",
      option_values: optionValues,
      option_prompt: optionValues.length > 0 ? normalizeOptionalText(values.option_prompt) : null,
      default_quantity: values.default_quantity,
      max_quantity: values.max_quantity,
      over_limit_script: values.over_limit_script,
      out_of_stock_script: values.out_of_stock_script,
      is_enabled: values.is_enabled,
    };
    saveItemMutation.mutate({ id: activeItem?.id, payload });
  };

  const handleSaveRetrievalStrategy = async () => {
    const values = await retrievalStrategyForm.validateFields();

    let objectAliasGroupsRaw: Record<string, unknown>;
    let objectGroupLabelsRaw: Record<string, unknown>;
    let objectQueryExpansionTemplatesRaw: Record<string, unknown>;
    let serviceSlotFollowUpTemplatesRaw: Record<string, unknown>;
    let serviceSlotClarifyTemplatesRaw: Record<string, unknown>;

    try {
      objectAliasGroupsRaw = parseJsonObject(values.object_alias_groups_json, "对象别名分组");
      objectGroupLabelsRaw = parseJsonObject(values.object_group_labels_json, "对象分组展示名");
      objectQueryExpansionTemplatesRaw = parseJsonObject(
        values.object_query_expansion_templates_json,
        "查询扩展模板"
      );
      serviceSlotFollowUpTemplatesRaw = parseJsonObject(
        values.service_slot_follow_up_templates_json,
        "服务槽位追问模板"
      );
      serviceSlotClarifyTemplatesRaw = parseJsonObject(
        values.service_slot_clarify_templates_json,
        "服务槽位澄清模板"
      );
    } catch (error) {
      messageApi.error(error instanceof Error ? error.message : "检索策略 JSON 解析失败");
      return;
    }

    const object_alias_groups: Record<string, string[]> = {};
    for (const [group, aliasesRaw] of Object.entries(objectAliasGroupsRaw)) {
      const normalizedGroup = group.trim();
      if (!normalizedGroup) {
        continue;
      }
      const aliases = normalizeStringArray(aliasesRaw);
      if (aliases.length > 0) {
        object_alias_groups[normalizedGroup] = aliases;
      }
    }

    const object_group_labels: Record<string, string> = {};
    for (const [group, labelRaw] of Object.entries(objectGroupLabelsRaw)) {
      const normalizedGroup = group.trim();
      if (!normalizedGroup || typeof labelRaw !== "string") {
        continue;
      }
      const label = labelRaw.trim();
      if (label) {
        object_group_labels[normalizedGroup] = label;
      }
    }

    const object_query_expansion_templates: Record<string, Record<string, string[]>> = {};
    for (const [group, templatesRaw] of Object.entries(objectQueryExpansionTemplatesRaw)) {
      const normalizedGroup = group.trim();
      if (!normalizedGroup || !templatesRaw || typeof templatesRaw !== "object" || Array.isArray(templatesRaw)) {
        continue;
      }
      const normalizedTemplates: Record<string, string[]> = {};
      for (const [templateKey, templateValuesRaw] of Object.entries(templatesRaw as Record<string, unknown>)) {
        const normalizedKey = templateKey.trim();
        if (!normalizedKey) {
          continue;
        }
        const templateValues = normalizeStringArray(templateValuesRaw);
        if (templateValues.length > 0) {
          normalizedTemplates[normalizedKey] = templateValues;
        }
      }
      if (Object.keys(normalizedTemplates).length > 0) {
        object_query_expansion_templates[normalizedGroup] = normalizedTemplates;
      }
    }

    const service_slot_follow_up_templates: Record<string, string[]> = {};
    for (const [templateKeyRaw, templatesRaw] of Object.entries(serviceSlotFollowUpTemplatesRaw)) {
      const templateKey = templateKeyRaw.trim();
      if (!templateKey) {
        continue;
      }
      const templates = normalizeStringArray(templatesRaw);
      if (templates.length > 0) {
        service_slot_follow_up_templates[templateKey] = templates;
      }
    }

    const service_slot_clarify_templates: Record<string, string[]> = {};
    for (const [templateKeyRaw, templatesRaw] of Object.entries(serviceSlotClarifyTemplatesRaw)) {
      const templateKey = templateKeyRaw.trim();
      if (!templateKey) {
        continue;
      }
      const templates = normalizeStringArray(templatesRaw);
      if (templates.length > 0) {
        service_slot_clarify_templates[templateKey] = templates;
      }
    }

    const payload: RetrievalStrategyConfigPayload = {
      focus_guard_enabled: Boolean(values.focus_guard_enabled),
      existence_consistency_guard_enabled: Boolean(values.existence_consistency_guard_enabled),
      object_alias_groups,
      object_group_labels,
      object_query_expansion_templates,
      existence_query_markers: splitLines(values.existence_query_markers),
      existence_negative_prefixes: splitLines(values.existence_negative_prefixes),
      existence_positive_prefixes: splitLines(values.existence_positive_prefixes),
      existence_positive_hints: splitLines(values.existence_positive_hints),
      service_slot_follow_up_templates,
      service_slot_clarify_templates,
    };

    saveRetrievalStrategyMutation.mutate(payload);
  };

  const handlePresetIntentEnabledChange = (intentCode: string, enabled: boolean) => {
    setIndustryPresetSelections((current) => {
      const intent = current[intentCode];
      if (!intent) {
        return current;
      }
      return {
        ...current,
        [intentCode]: {
          ...intent,
          enabled,
        },
      };
    });
  };

  const handlePresetSlotEnabledChange = (intentCode: string, slotKey: string, enabled: boolean) => {
    setIndustryPresetSelections((current) => {
      const intent = current[intentCode];
      const slot = intent?.slots[slotKey];
      if (!intent || !slot) {
        return current;
      }
      return {
        ...current,
        [intentCode]: {
          ...intent,
          slots: {
            ...intent.slots,
            [slotKey]: {
              ...slot,
              enabled,
            },
          },
        },
      };
    });
  };

  const handlePresetSlotRequiredChange = (intentCode: string, slotKey: string, isRequired: boolean) => {
    setIndustryPresetSelections((current) => {
      const intent = current[intentCode];
      const slot = intent?.slots[slotKey];
      if (!intent || !slot) {
        return current;
      }
      return {
        ...current,
        [intentCode]: {
          ...intent,
          slots: {
            ...intent.slots,
            [slotKey]: {
              ...slot,
              isRequired,
            },
          },
        },
      };
    });
  };

  const handlePresetEnableAllIntents = () => {
    setIndustryPresetSelections((current) =>
      Object.fromEntries(
        Object.entries(current).map(([intentCode, intentState]) => [
          intentCode,
          {
            ...intentState,
            enabled: true,
          },
        ])
      )
    );
  };

  const handlePresetResetDefaults = () => {
    if (!industryPresetQuery.data) {
      return;
    }
    setIndustryPresetSelections(buildPresetSelectionState(industryPresetQuery.data.intents));
  };

  const handleApplyIndustryPreset = () => {
    const intents = industryPresetQuery.data?.intents ?? [];
    const payload: IndustryPresetApplyIntentSelectionPayload[] = intents.map((intent) => {
      const selection = industryPresetSelections[intent.intent_code];
      const slotSelections: IndustryPresetApplySlotSelectionPayload[] = intent.slots.map((slot) => {
        const slotSelection = selection?.slots[slot.slot_key];
        return {
          slot_key: slot.slot_key,
          enabled: slotSelection?.enabled ?? true,
          is_required: slotSelection?.isRequired ?? slot.is_required_default,
        };
      });

      return {
        intent_code: intent.intent_code,
        enabled: selection?.enabled ?? true,
        slot_selections: slotSelections,
      };
    });

    applyIndustryPresetMutation.mutate(payload);
  };

  const handleOpenItemImport = () => {
    itemImportInputRef.current?.click();
  };

  const handleItemImportFileSelected = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.currentTarget.value = "";
    if (!file) {
      return;
    }
    importItemCatalogMutation.mutate(file);
  };

  const itemCatalogContent = (
    <Tabs
      items={[
        {
          key: "catalog",
          label: "物品清单",
          children: (
            <Space direction="vertical" size="middle" style={{ width: "100%" }}>
              <Space wrap>
                <Button
                  type="primary"
                  onClick={() => {
                    setActiveItem(null);
                    itemForm.resetFields();
                    itemForm.setFieldsValue({
                      guide_trigger_mode: "first_hit_always",
                      default_quantity: 1,
                      max_quantity: 3,
                      is_enabled: true,
                    });
                    setItemOpen(true);
                  }}
                >
                  新增物品
                </Button>
                <Button
                  onClick={handleOpenItemImport}
                  loading={importItemCatalogMutation.isPending}
                >
                  批量导入（Excel）
                </Button>
                <input
                  ref={itemImportInputRef}
                  type="file"
                  accept=".xlsx,.xlsm,.xltx,.xltm"
                  style={{ display: "none" }}
                  onChange={handleItemImportFileSelected}
                />
              </Space>
              <Space wrap>
                <Input
                  value={itemCatalogSearchInput}
                  onChange={(event) => setItemCatalogSearchInput(event.target.value)}
                  onPressEnter={handleSearchItemCatalog}
                  allowClear
                  placeholder="搜索物品名称 / 别称 / 可选值"
                  style={{ width: 320 }}
                />
                <Button onClick={handleSearchItemCatalog}>搜索</Button>
                <Button onClick={handleResetItemCatalogSearch}>重置</Button>
              </Space>
              <Space wrap>
                <Button onClick={handleSelectAllItems}>全选当前筛选</Button>
                <Button onClick={() => setSelectedItemIds([])} disabled={!selectedItemIds.length}>
                  清空选择
                </Button>
                <Popconfirm
                  title={`确认删除已选中的 ${selectedItemIds.length} 个物品？`}
                  onConfirm={handleDeleteSelectedItems}
                  disabled={!selectedItemIds.length}
                >
                  <Button
                    danger
                    disabled={!selectedItemIds.length}
                    loading={deleteItemBatchMutation.isPending}
                  >
                    批量删除已选
                  </Button>
                </Popconfirm>
                <Popconfirm
                  title={`确认一键删除当前筛选结果（共 ${filteredItemCatalogItems.length} 个物品）？`}
                  onConfirm={handleDeleteAllItems}
                  disabled={!filteredItemCatalogItems.length}
                >
                  <Button
                    danger
                    disabled={!filteredItemCatalogItems.length}
                    loading={deleteItemBatchMutation.isPending}
                  >
                    一键全部删除
                  </Button>
                </Popconfirm>
              </Space>
              <Table
                rowKey="id"
                loading={itemsQuery.isLoading}
                dataSource={filteredItemCatalogItems}
                columns={itemColumns}
                rowSelection={itemRowSelection}
                pagination={{
                  current: itemCatalogPage,
                  pageSize: itemCatalogPageSize,
                  total: filteredItemCatalogItems.length,
                  showSizeChanger: true,
                  showTotal: (total, range) => `第 ${range[0]}-${range[1]} 条 / 共 ${total} 条`,
                  onChange: (page, pageSize) => {
                    setItemCatalogPage(page);
                    setItemCatalogPageSize(pageSize);
                  },
                }}
              />
            </Space>
          ),
        },
        {
          key: "template",
          label: "物品清单模板",
          children: (
            <Space direction="vertical" size="middle" style={{ width: "100%" }}>
              <Alert
                type="info"
                showIcon
                message={itemTemplateQuery.data?.template_name ?? "物品清单模板"}
                description={`模板来自你导入的 Excel，可一键采用到当前酒店。当前模板共 ${
                  itemTemplateQuery.data?.total ?? 0
                } 条。`}
              />
              <Space wrap>
                <Button
                  type="primary"
                  onClick={() => applyItemTemplateMutation.mutate()}
                  loading={applyItemTemplateMutation.isPending}
                  disabled={itemTemplateQuery.isLoading || !itemTemplateQuery.data}
                >
                  采用模板到当前酒店
                </Button>
              </Space>
              <Space wrap>
                <Input
                  value={itemTemplateSearchInput}
                  onChange={(event) => setItemTemplateSearchInput(event.target.value)}
                  onPressEnter={handleSearchItemTemplate}
                  allowClear
                  placeholder="搜索物品名称 / 别称 / 可选值"
                  style={{ width: 320 }}
                />
                <Button onClick={handleSearchItemTemplate}>搜索</Button>
                <Button onClick={handleResetItemTemplateSearch}>重置</Button>
              </Space>
              <Table
                rowKey={(record) => record.item_name}
                loading={itemTemplateQuery.isLoading}
                dataSource={filteredItemTemplateItems}
                columns={itemTemplateColumns}
                pagination={{
                  current: itemTemplatePage,
                  pageSize: itemTemplatePageSize,
                  total: filteredItemTemplateItems.length,
                  showSizeChanger: true,
                  showTotal: (total, range) => `第 ${range[0]}-${range[1]} 条 / 共 ${total} 条`,
                  onChange: (page, pageSize) => {
                    setItemTemplatePage(page);
                    setItemTemplatePageSize(pageSize);
                  },
                }}
              />
            </Space>
          ),
        },
      ]}
    />
  );

  return (
    <div>
      {contextHolder}
      <Typography.Title level={2}>{isItemCatalogPage ? "物品清单配置" : "服务配置"}</Typography.Title>
      <Typography.Paragraph type="secondary">
        {isItemCatalogPage
          ? `当前酒店：${currentHotel?.name ?? "未选择"}。在此维护送物场景的物品清单配置（别称、数量策略、引导话术、可选值话术等），运行时会按当前配置触发。`
          : `当前酒店：${currentHotel?.name ?? "未选择"}。当前已支持服务意图、槽位模板、酒店级槽位绑定配置。后续 FSM、多轮和澄清逻辑会基于这里的配置运行。`}
      </Typography.Paragraph>

      <Card>
        {isItemCatalogPage ? (
          itemCatalogContent
        ) : (
          <Tabs
            items={[
            {
              key: "industry-template",
              label: "行业模板",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Alert
                    type="info"
                    showIcon
                    message="酒店行业模板"
                    description="一键初始化常用服务意图与槽位。可按需勾选启用项，并把槽位改成必填/选填。"
                  />

                  <Space wrap>
                    <Button onClick={handlePresetEnableAllIntents}>全部启用意图</Button>
                    <Button onClick={handlePresetResetDefaults}>恢复默认</Button>
                    <Button
                      type="primary"
                      onClick={handleApplyIndustryPreset}
                      loading={applyIndustryPresetMutation.isPending}
                      disabled={industryPresetQuery.isLoading || !industryPresetQuery.data}
                    >
                      应用到当前酒店
                    </Button>
                  </Space>

                  {industryPresetQuery.isLoading ? (
                    <Typography.Text type="secondary">行业模板加载中...</Typography.Text>
                  ) : null}

                  {!industryPresetQuery.isLoading && !industryPresetQuery.data ? (
                    <Typography.Text type="danger">行业模板加载失败，请稍后重试。</Typography.Text>
                  ) : null}

                  {(industryPresetQuery.data?.intents ?? []).map((intent) => {
                    const intentSelection = industryPresetSelections[intent.intent_code];
                    const intentEnabled = intentSelection?.enabled ?? true;

                    return (
                      <Card
                        key={intent.intent_code}
                        size="small"
                        title={
                          <Space wrap>
                            <Checkbox
                              checked={intentEnabled}
                              onChange={(event) =>
                                handlePresetIntentEnabledChange(intent.intent_code, event.target.checked)
                              }
                            >
                              {intent.intent_name}
                            </Checkbox>
                            <Tag>{intent.intent_code}</Tag>
                          </Space>
                        }
                      >
                        {intent.description ? (
                          <Typography.Paragraph type="secondary">
                            {intent.description}
                          </Typography.Paragraph>
                        ) : null}

                        <Space direction="vertical" size="small" style={{ width: "100%" }}>
                          {intent.slots.map((slot) => {
                            const slotSelection = intentSelection?.slots[slot.slot_key];
                            const slotEnabled = slotSelection?.enabled ?? true;
                            const slotRequired = slotSelection?.isRequired ?? slot.is_required_default;
                            const slotTypeLabel = slotTypeLabels[slot.slot_type] ?? slot.slot_type;
                            return (
                              <div
                                key={`${intent.intent_code}.${slot.slot_key}`}
                                style={{
                                  display: "flex",
                                  justifyContent: "space-between",
                                  alignItems: "center",
                                  gap: 8,
                                  border: "1px solid #f0f0f0",
                                  borderRadius: 8,
                                  padding: "8px 12px",
                                }}
                              >
                                <Space wrap>
                                  <Checkbox
                                    checked={slotEnabled}
                                    disabled={!intentEnabled}
                                    onChange={(event) =>
                                      handlePresetSlotEnabledChange(
                                        intent.intent_code,
                                        slot.slot_key,
                                        event.target.checked
                                      )
                                    }
                                  >
                                    {slot.slot_name}
                                  </Checkbox>
                                  <Tag>{slot.slot_key}</Tag>
                                  <Tag color="blue">{slotTypeLabel}</Tag>
                                </Space>
                                <Space align="center">
                                  <Typography.Text type="secondary">必填</Typography.Text>
                                  <Switch
                                    checked={slotRequired}
                                    disabled={!intentEnabled || !slotEnabled}
                                    onChange={(checked) =>
                                      handlePresetSlotRequiredChange(intent.intent_code, slot.slot_key, checked)
                                    }
                                  />
                                </Space>
                              </div>
                            );
                          })}
                        </Space>
                      </Card>
                    );
                  })}
                </Space>
              ),
            },
            {
              key: "service-intents",
              label: "服务意图",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Space wrap>
                    <Button
                      type="primary"
                      onClick={() => {
                        setActiveIntent(null);
                        intentForm.resetFields();
                        intentForm.setFieldsValue({
                          priority: 100,
                          confirmation_template: "好的，已为您记录 {summary}，请确认是否这样安排。",
                          completion_template: "好的，{summary} 已为您安排，请稍候。",
                          more_help_template: "请问还有其他需要帮助的吗？",
                          cancel_template: "好的，本次需求已取消。",
                          action_type: "broadcast",
                          validity_type: "permanent",
                          valid_from: undefined,
                          valid_to: undefined,
                          cycle_start_date: undefined,
                          cycle_end_date: undefined,
                          cycle_start_time: undefined,
                          cycle_end_time: undefined,
                          execution_windows: [],
                          is_enabled: true,
                        });
                        setIntentOpen(true);
                      }}
	                    >
	                      新增服务意图
	                    </Button>
	                    <Button onClick={handleSelectAllServiceIntents}>全选当前筛选</Button>
	                    <Button onClick={() => setSelectedServiceIntentIds([])} disabled={!selectedServiceIntentIds.length}>
	                      清空选择
	                    </Button>
                    <Popconfirm
                      title={`确认删除已选中的 ${selectedServiceIntentIds.length} 个服务意图？`}
                      onConfirm={handleDeleteSelectedServiceIntents}
                      disabled={!selectedServiceIntentIds.length}
                    >
                      <Button
                        danger
                        disabled={!selectedServiceIntentIds.length}
                        loading={deleteIntentBatchMutation.isPending}
                      >
                        批量删除已选
                      </Button>
	                    </Popconfirm>
	                    <Popconfirm
	                      title={`确认一键删除当前筛选结果（共 ${filteredServiceIntentItems.length} 个）？`}
	                      onConfirm={handleDeleteAllServiceIntents}
	                      disabled={!filteredServiceIntentItems.length}
	                    >
	                      <Button
	                        danger
	                        disabled={!filteredServiceIntentItems.length}
	                        loading={deleteIntentBatchMutation.isPending}
	                      >
	                        一键全部删除
	                      </Button>
	                    </Popconfirm>
	                  </Space>
	                  <Space wrap size={[8, 8]}>
	                    <Input
	                      allowClear
	                      value={serviceIntentSearchInput}
	                      onChange={(event) => setServiceIntentSearchInput(event.target.value)}
	                      onPressEnter={handleSearchServiceIntent}
	                      placeholder="搜索服务名称 / 编码 / 示例语句"
	                      style={{ width: 360 }}
	                    />
	                    <Button onClick={handleSearchServiceIntent}>搜索</Button>
	                    <Button onClick={handleResetServiceIntentSearch}>重置</Button>
	                  </Space>
	                  <Table
	                    rowKey="id"
	                    loading={serviceIntentsQuery.isLoading}
	                    dataSource={filteredServiceIntentItems}
	                    columns={intentColumns}
	                    rowSelection={serviceIntentRowSelection}
	                    pagination={{
	                      current: serviceIntentPage,
	                      pageSize: serviceIntentPageSize,
	                      total: filteredServiceIntentItems.length,
	                      showSizeChanger: true,
	                      pageSizeOptions: ["10", "20", "50"],
	                      showTotal: (total) => `共 ${total} 条`,
	                      onChange: (page, pageSize) => {
	                        setServiceIntentPage(page);
	                        setServiceIntentPageSize(pageSize);
	                      },
	                    }}
	                  />
	                </Space>
	              ),
	            },
            {
              key: "slots",
              label: "槽位模板",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Space wrap>
                    <Button
                      type="primary"
                      onClick={() => {
                        setActiveSlot(null);
                        slotForm.resetFields();
                        slotForm.setFieldsValue({
                          slot_type: "text",
                          is_multi_value: false,
                          allow_llm_guess: true,
                          is_enabled: true,
                        });
                        setSlotOpen(true);
                      }}
	                    >
	                      新增槽位模板
	                    </Button>
	                    <Button onClick={handleSelectAllSlots}>全选当前筛选</Button>
	                    <Button onClick={() => setSelectedSlotIds([])} disabled={!selectedSlotIds.length}>
	                      清空选择
	                    </Button>
                    <Popconfirm
                      title={`确认删除已选中的 ${selectedSlotIds.length} 个槽位模板？`}
                      onConfirm={handleDeleteSelectedSlots}
                      disabled={!selectedSlotIds.length}
                    >
                      <Button
                        danger
                        disabled={!selectedSlotIds.length}
                        loading={deleteSlotBatchMutation.isPending}
                      >
                        批量删除已选
                      </Button>
	                    </Popconfirm>
	                    <Popconfirm
	                      title={`确认一键删除当前筛选结果（共 ${filteredSlotItems.length} 个）？`}
	                      onConfirm={handleDeleteAllSlots}
	                      disabled={!filteredSlotItems.length}
	                    >
	                      <Button
	                        danger
	                        disabled={!filteredSlotItems.length}
	                        loading={deleteSlotBatchMutation.isPending}
	                      >
	                        一键全部删除
	                      </Button>
	                    </Popconfirm>
	                  </Space>
	                  <Space wrap size={[8, 8]}>
	                    <Input
	                      allowClear
	                      value={slotSearchInput}
	                      onChange={(event) => setSlotSearchInput(event.target.value)}
	                      onPressEnter={handleSearchSlot}
	                      placeholder="搜索槽位名称 / Key / 枚举值 / 校验规则"
	                      style={{ width: 360 }}
	                    />
	                    <Button onClick={handleSearchSlot}>搜索</Button>
	                    <Button onClick={handleResetSlotSearch}>重置</Button>
	                  </Space>
	                  <Table
	                    rowKey="id"
	                    loading={slotsQuery.isLoading}
	                    dataSource={filteredSlotItems}
	                    columns={slotColumns}
	                    rowSelection={slotRowSelection}
	                    pagination={{
	                      current: slotPage,
	                      pageSize: slotPageSize,
	                      total: filteredSlotItems.length,
	                      showSizeChanger: true,
	                      pageSizeOptions: ["10", "20", "50"],
	                      showTotal: (total) => `共 ${total} 条`,
	                      onChange: (page, pageSize) => {
	                        setSlotPage(page);
	                        setSlotPageSize(pageSize);
	                      },
	                    }}
	                  />
	                </Space>
	              ),
	            },
            {
              key: "bindings",
              label: "槽位绑定",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Typography.Text type="secondary">
                    同一个服务意图在不同酒店可以绑定不同槽位组合。当前页面展示当前酒店下的绑定关系。
                  </Typography.Text>
                  <Space wrap style={{ justifyContent: "space-between", width: "100%" }}>
                    <Button
                      type="primary"
                      disabled={
                        (serviceIntentsQuery.data?.items.length ?? 0) === 0 ||
                        (slotsQuery.data?.items.length ?? 0) === 0
                      }
                      onClick={() => {
                        setActiveBinding(null);
                        bindingForm.resetFields();
                        bindingForm.setFieldsValue({
                          display_order: 1,
                          is_required: true,
                          is_enabled: true,
                        });
                        setBindingOpen(true);
                      }}
                    >
                      新增槽位绑定
                    </Button>
                    <Segmented
                      value={bindingViewMode}
                      onChange={(value) => setBindingViewMode(value as BindingViewMode)}
	                      options={[
	                        { label: "按服务分组", value: "grouped" },
	                        { label: "全部列表", value: "flat" },
	                      ]}
	                    />
	                  </Space>
	                  <Space wrap>
	                    <Button onClick={handleSelectAllBindings}>全选当前筛选</Button>
	                    <Button onClick={() => setSelectedBindingIds([])} disabled={!selectedBindingIds.length}>
	                      清空选择
	                    </Button>
                    <Popconfirm
                      title={`确认删除已选中的 ${selectedBindingIds.length} 条槽位绑定？`}
                      onConfirm={handleDeleteSelectedBindings}
                      disabled={!selectedBindingIds.length}
                    >
                      <Button
                        danger
                        disabled={!selectedBindingIds.length}
                        loading={deleteBindingBatchMutation.isPending}
                      >
                        批量删除已选
                      </Button>
	                    </Popconfirm>
	                    <Popconfirm
	                      title={`确认一键删除当前筛选结果（共 ${filteredBindingItems.length} 条）？`}
	                      onConfirm={handleDeleteAllBindings}
	                      disabled={!filteredBindingItems.length}
	                    >
	                      <Button
	                        danger
	                        disabled={!filteredBindingItems.length}
	                        loading={deleteBindingBatchMutation.isPending}
	                      >
	                        一键全部删除
	                      </Button>
	                    </Popconfirm>
	                  </Space>
	                  <Space wrap size={[8, 8]}>
	                    <Input
	                      allowClear
	                      value={bindingSearchInput}
	                      onChange={(event) => setBindingSearchInput(event.target.value)}
	                      onPressEnter={handleSearchBinding}
	                      placeholder="搜索服务名称 / 槽位 / 覆盖配置"
	                      style={{ width: 360 }}
	                    />
	                    <Button onClick={handleSearchBinding}>搜索</Button>
	                    <Button onClick={handleResetBindingSearch}>重置</Button>
	                  </Space>

	                  {bindingViewMode === "grouped" ? (
	                    filteredBindingGroups.length > 0 ? (
	                      <Space direction="vertical" size="middle" style={{ width: "100%" }}>
	                        <Collapse
	                          size="small"
	                          items={paginatedBindingGroups.map((group) => {
	                            const totalCount = group.bindings.length;
	                            const requiredCount = group.bindings.filter((item) => item.is_required).length;
	                            const enabledCount = group.bindings.filter((item) => item.is_enabled).length;
	                            return {
	                              key: group.serviceIntentId,
	                              label: (
	                                <Space wrap>
	                                  <Typography.Text strong>{group.serviceIntentName}</Typography.Text>
	                                  <Tag>{group.serviceIntentCode}</Tag>
	                                  <Tag color="blue">{totalCount} 个槽位</Tag>
	                                  <Tag color="orange">必填 {requiredCount}</Tag>
	                                  <Tag color={enabledCount === totalCount ? "green" : "default"}>
	                                    启用 {enabledCount}
	                                  </Tag>
	                                </Space>
	                              ),
	                              children: (
	                                <Table
	                                  rowKey="id"
	                                  size="small"
	                                  dataSource={group.bindings}
	                                  columns={bindingBaseColumns}
	                                  rowSelection={{
	                                    selectedRowKeys: selectedBindingIds.filter((id) =>
	                                      group.bindings.some((binding) => binding.id === id)
	                                    ),
	                                    onChange: (selectedRowKeys) =>
	                                      handleBindingGroupSelectionChange(group.bindings, selectedRowKeys),
	                                  }}
	                                  pagination={false}
	                                />
	                              ),
	                            };
	                          })}
	                        />
	                        <Pagination
	                          current={bindingPage}
	                          pageSize={bindingPageSize}
	                          total={filteredBindingGroups.length}
	                          showSizeChanger
	                          pageSizeOptions={["10", "20", "50"]}
	                          showTotal={(total) => `共 ${total} 个服务`}
	                          onChange={(page, pageSize) => {
	                            setBindingPage(page);
	                            setBindingPageSize(pageSize);
	                          }}
	                        />
	                      </Space>
	                    ) : (
	                      <Empty
	                        image={Empty.PRESENTED_IMAGE_SIMPLE}
                        description="当前暂无槽位绑定，可先点击上方新增"
                      />
                    )
                  ) : (
                    <Table
	                      rowKey="id"
	                      size="small"
	                      loading={bindingsQuery.isLoading}
	                      dataSource={filteredBindingItems}
	                      columns={bindingColumns}
	                      rowSelection={bindingRowSelection}
	                      pagination={{
	                        current: bindingPage,
	                        pageSize: bindingPageSize,
	                        total: filteredBindingItems.length,
	                        showSizeChanger: true,
	                        pageSizeOptions: ["10", "20", "50"],
	                        showTotal: (total) => `共 ${total} 条`,
	                        onChange: (page, pageSize) => {
	                          setBindingPage(page);
	                          setBindingPageSize(pageSize);
	                        },
	                      }}
	                    />
	                  )}
	                </Space>
	              ),
            },
            {
              key: "retrieval-strategy",
              label: "检索策略",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Typography.Text type="secondary">
                    用于配置 RAG 检索对象词、查询扩展模板和有无判断守护规则。修改后立即影响当前酒店的召回与守护行为。
                  </Typography.Text>
                  <Form form={retrievalStrategyForm} layout="vertical">
                    <Space size="large" wrap>
                      <Form.Item
                        label="启用焦点守护（主题不一致拦截）"
                        name="focus_guard_enabled"
                        valuePropName="checked"
                        tooltip="开启后会校验问题主题与答案主题是否一致，降低答非所问。"
                      >
                        <Switch />
                      </Form.Item>
                      <Form.Item
                        label="启用有无一致性守护（防答非所问）"
                        name="existence_consistency_guard_enabled"
                        valuePropName="checked"
                        tooltip="针对“有没有/是否提供”类问题，优先保证肯否语义一致。"
                      >
                        <Switch />
                      </Form.Item>
                    </Space>

                    <Form.Item
                      label="对象别名分组（JSON）"
                      name="object_alias_groups_json"
                      rules={[{ required: true, message: "请填写对象别名分组 JSON" }]}
                      tooltip="定义同一对象的同义词集合，例如 umbrella 对应 雨伞、伞。"
                    >
                      <Input.TextArea rows={10} />
                    </Form.Item>

                    <Form.Item
                      label="对象分组展示名（JSON）"
                      name="object_group_labels_json"
                      rules={[{ required: true, message: "请填写对象分组展示名 JSON" }]}
                      tooltip="给对象分组配置人类可读名称，便于日志与诊断展示。"
                    >
                      <Input.TextArea rows={6} />
                    </Form.Item>

                    <Form.Item
                      label="查询扩展模板（JSON）"
                      name="object_query_expansion_templates_json"
                      rules={[{ required: true, message: "请填写查询扩展模板 JSON" }]}
                      tooltip="定义检索改写模板，提升语义召回覆盖。"
                    >
                      <Input.TextArea rows={12} />
                    </Form.Item>

                    <Form.Item
                      label="服务槽位追问模板（JSON）"
                      name="service_slot_follow_up_templates_json"
                      rules={[{ required: true, message: "请填写服务槽位追问模板 JSON" }]}
                      tooltip="按槽位配置缺槽追问话术模板。"
                    >
                      <Input.TextArea rows={8} />
                    </Form.Item>

                    <Form.Item
                      label="服务槽位澄清模板（JSON）"
                      name="service_slot_clarify_templates_json"
                      rules={[{ required: true, message: "请填写服务槽位澄清模板 JSON" }]}
                      tooltip="按槽位配置歧义澄清话术模板。"
                    >
                      <Input.TextArea rows={8} />
                    </Form.Item>

                    <Form.Item
                      label="有无问题标记词（每行一个）"
                      name="existence_query_markers"
                      tooltip="用于识别“是否有/是否提供”类问题。"
                    >
                      <Input.TextArea rows={4} placeholder="例如：有吗 / 有没有 / 是否提供" />
                    </Form.Item>
                    <Form.Item
                      label="有无否定前缀（每行一个）"
                      name="existence_negative_prefixes"
                      tooltip="回答中命中这些前缀时判定为否定语义。"
                    >
                      <Input.TextArea rows={4} placeholder="例如：没有 / 不提供 / 暂无" />
                    </Form.Item>
                    <Form.Item
                      label="有无肯定前缀（每行一个）"
                      name="existence_positive_prefixes"
                      tooltip="回答中命中这些前缀时判定为肯定语义。"
                    >
                      <Input.TextArea rows={4} placeholder="例如：有 / 提供 / 开放 / 可用" />
                    </Form.Item>
                    <Form.Item
                      label="有无肯定提示词（每行一个）"
                      name="existence_positive_hints"
                      tooltip="无明显肯否前缀时，用于辅助判断为肯定的关键词。"
                    >
                      <Input.TextArea rows={4} placeholder="例如：开放时间 / 可前往 / 可使用" />
                    </Form.Item>

                    <Button
                      type="primary"
                      onClick={handleSaveRetrievalStrategy}
                      loading={saveRetrievalStrategyMutation.isPending}
                      disabled={retrievalStrategyQuery.isLoading}
                    >
                      保存检索策略
                    </Button>
                  </Form>
                </Space>
              ),
            },
            ]}
          />
        )}
      </Card>

      <Modal
        title={activeIntent ? "编辑服务意图" : "新增服务意图"}
        open={intentOpen}
        onCancel={() => {
          setIntentOpen(false);
          setActiveIntent(null);
        }}
        onOk={handleSaveIntent}
        confirmLoading={saveIntentMutation.isPending}
        width={820}
      >
        <Form form={intentForm} layout="vertical">
          <Form.Item
            label="意图编码"
            name="intent_code"
            rules={[{ required: true }]}
            tooltip="服务意图唯一编码，建议英文下划线命名，创建后尽量保持稳定。"
          >
            <Input placeholder="例如 deliver_items / repair / laundry" />
          </Form.Item>
          <Form.Item
            label="服务名称"
            name="intent_name"
            rules={[{ required: true }]}
            tooltip="面向运营同学的显示名称。"
          >
            <Input />
          </Form.Item>
          <Form.Item label="描述" name="description" tooltip="配置备注，不直接参与执行。">
            <Input.TextArea rows={3} />
          </Form.Item>
          <Form.Item label="示例语句" name="example_utterances" tooltip="每行一条示例表达，用于意图识别。">
            <Input.TextArea rows={4} placeholder="每行一条" />
          </Form.Item>
          <Form.Item
            label="优先级"
            name="priority"
            rules={[{ required: true }]}
            tooltip="冲突时优先命中的顺序，数字越小优先级越高。"
          >
            <InputNumber min={1} max={999} style={{ width: "100%" }} />
          </Form.Item>
          <Form.Item
            label="确认模板"
            name="confirmation_template"
            rules={[{ required: true }]}
            tooltip="槽位收集完成后的确认话术模板。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item
            label="完成模板"
            name="completion_template"
            rules={[{ required: true }]}
            tooltip="执行完成后返回给用户的话术模板。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item
            label="更多帮助模板"
            name="more_help_template"
            rules={[{ required: true }]}
            tooltip="完成后继续询问“是否还需要其他帮助”的话术。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item
            label="取消模板"
            name="cancel_template"
            rules={[{ required: true }]}
            tooltip="用户取消服务时的回复话术。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item
            label="动作类型"
            name="action_type"
            rules={[{ required: true, message: "请选择动作类型" }]}
            tooltip="控制最终动作：仅播报、播报转人工或播报挂断。"
          >
            <Select options={actionTypeOptions} />
          </Form.Item>
          <Form.Item
            label="n次转人工"
            name="manual_transfer_round"
            tooltip="达到该轮次后可触发人工处理策略，留空表示不限制"
          >
            <InputNumber min={1} max={99} style={{ width: "100%" }} placeholder="例如 2" />
          </Form.Item>
          <Form.Item
            label="转接号码名称"
            name="transfer_target_name"
            tooltip="动作包含转人工时用于展示，例如前台值班。"
          >
            <Input placeholder="例如 前台值班" />
          </Form.Item>
          <Form.Item label="转接号码" name="transfer_target_number" tooltip="动作包含转人工时实际拨转的号码。">
            <Input placeholder="例如 8888" />
          </Form.Item>
          <Form.Item label="工单ID" name="work_order_type_id" tooltip="填写后该服务会携带工单类型发起下游工单。">
            <Input placeholder="例如 WORKORDER_DELIVER" />
          </Form.Item>
          <Form.Item
            label="生效信息"
            name="validity_type"
            rules={[{ required: true, message: "请选择生效信息" }]}
            tooltip="控制服务意图生效周期：永久、固定时间或循环时间。"
          >
            <Select options={validityTypeOptions} />
          </Form.Item>
          <Form.Item noStyle dependencies={["validity_type"]}>
            {({ getFieldValue }) =>
              getFieldValue("validity_type") === "permanent" ? (
                <Typography.Text type="secondary">永久生效无需设置开始/结束时间。</Typography.Text>
              ) : (
                <Space direction="vertical" style={{ width: "100%" }} size={0}>
                  <Form.Item noStyle dependencies={["validity_type"]}>
                    {({ getFieldValue: getValidityTypeValue }) =>
                      getValidityTypeValue("validity_type") === "fixed_time" ? (
                        <Space direction="vertical" style={{ width: "100%" }} size={0}>
                          <Form.Item
                            label="固定时效开始时间"
                            name="valid_from"
                            rules={[{ required: true, message: "请设置开始时间" }]}
                            tooltip="固定时效生效起始时间。"
                          >
                            <Input type="datetime-local" />
                          </Form.Item>
                          <Form.Item
                            label="固定时效结束时间"
                            name="valid_to"
                            rules={[{ required: true, message: "请设置结束时间" }]}
                            tooltip="固定时效截止时间。"
                          >
                            <Input type="datetime-local" />
                          </Form.Item>
                        </Space>
                      ) : (
                        <Space direction="vertical" style={{ width: "100%" }} size={0}>
                          <Typography.Text type="secondary">
                            循环时效：设置循环日期区间 + 每天循环时间区间（例如 2026-04-01 到 2026-10-31，每天 09:00-22:00）。
                          </Typography.Text>
                          <Space wrap style={{ width: "100%" }}>
                            <Form.Item
                              label="循环开始日期"
                              name="cycle_start_date"
                              rules={[{ required: true, message: "请设置循环开始日期" }]}
                              style={{ minWidth: 220, marginBottom: 0 }}
                              tooltip="循环生效的起始日期。"
                            >
                              <Input type="date" />
                            </Form.Item>
                            <Form.Item
                              label="循环结束日期"
                              name="cycle_end_date"
                              rules={[{ required: true, message: "请设置循环结束日期" }]}
                              style={{ minWidth: 220, marginBottom: 0 }}
                              tooltip="循环生效的截止日期。"
                            >
                              <Input type="date" />
                            </Form.Item>
                          </Space>
                          <Space wrap style={{ width: "100%" }}>
                            <Form.Item
                              label="循环开始时间"
                              name="cycle_start_time"
                              rules={[{ required: true, message: "请设置循环开始时间" }]}
                              style={{ minWidth: 220, marginBottom: 0 }}
                              tooltip="每天开始生效时间。"
                            >
                              <Input type="time" />
                            </Form.Item>
                            <Form.Item
                              label="循环结束时间"
                              name="cycle_end_time"
                              rules={[{ required: true, message: "请设置循环结束时间" }]}
                              style={{ minWidth: 220, marginBottom: 0 }}
                              tooltip="每天结束生效时间。"
                            >
                              <Input type="time" />
                            </Form.Item>
                          </Space>
                        </Space>
                      )
                    }
                  </Form.Item>
                </Space>
              )
            }
          </Form.Item>
          <Form.List name="execution_windows">
            {(fields, { add, remove }) => (
              <Space direction="vertical" style={{ width: "100%" }} size="middle">
                <Space align="center" style={{ justifyContent: "space-between", width: "100%" }}>
                  <Typography.Text strong>时段执行策略（可选）</Typography.Text>
                  <Button
                    type="dashed"
                    onClick={() =>
                      add({
                        mode: "collect_and_execute",
                        weekdays: [],
                        start_time: "00:00",
                        end_time: "23:59",
                        priority: 100,
                        is_enabled: true,
                      })
                    }
                  >
                    添加时段规则
                  </Button>
                </Space>
                {fields.length === 0 ? (
                  <Typography.Text type="secondary">
                    未配置时段策略时，默认始终走提槽并执行。
                  </Typography.Text>
                ) : null}
                {fields.map((field) => (
                  <Card key={field.key} size="small">
                    <Space direction="vertical" style={{ width: "100%" }} size="small">
                      <Space wrap style={{ width: "100%" }}>
                        <Form.Item
                          label="规则名"
                          name={[field.name, "rule_name"]}
                          style={{ minWidth: 180, marginBottom: 0 }}
                          tooltip="便于识别该时段策略用途，例如“周末转人工”。"
                        >
                          <Input placeholder="例如 周末转人工" />
                        </Form.Item>
                        <Form.Item
                          label="执行方式"
                          name={[field.name, "mode"]}
                          rules={[{ required: true, message: "请选择执行方式" }]}
                          style={{ minWidth: 160, marginBottom: 0 }}
                          tooltip="提槽并执行或直接转人工。"
                        >
                          <Select options={serviceExecutionModeOptions} />
                        </Form.Item>
                        <Form.Item
                          label="优先级"
                          name={[field.name, "priority"]}
                          rules={[{ required: true, message: "请设置优先级" }]}
                          style={{ width: 130, marginBottom: 0 }}
                          tooltip="多条规则同时命中时按优先级选择，数字越小优先。"
                        >
                          <InputNumber min={1} max={999} style={{ width: "100%" }} />
                        </Form.Item>
                        <Form.Item
                          label="启用"
                          name={[field.name, "is_enabled"]}
                          valuePropName="checked"
                          style={{ marginBottom: 0 }}
                          tooltip="关闭后该规则不参与匹配。"
                        >
                          <Switch />
                        </Form.Item>
                      </Space>
                      <Space wrap style={{ width: "100%" }}>
                        <Form.Item
                          label="星期"
                          name={[field.name, "weekdays"]}
                          tooltip="留空表示每天生效"
                          style={{ minWidth: 280, marginBottom: 0 }}
                        >
                          <Select mode="multiple" allowClear options={weekdayOptions} placeholder="默认每天" />
                        </Form.Item>
                        <Form.Item
                          label="开始时间"
                          name={[field.name, "start_time"]}
                          style={{ width: 150, marginBottom: 0 }}
                          tooltip="该规则每日开始生效时间。"
                        >
                          <Input type="time" />
                        </Form.Item>
                        <Form.Item
                          label="结束时间"
                          name={[field.name, "end_time"]}
                          style={{ width: 150, marginBottom: 0 }}
                          tooltip="该规则每日结束生效时间。"
                        >
                          <Input type="time" />
                        </Form.Item>
                        <Button danger type="link" onClick={() => remove(field.name)}>
                          删除规则
                        </Button>
                      </Space>
                    </Space>
                  </Card>
                ))}
              </Space>
            )}
          </Form.List>
          <Form.Item label="启用状态" name="is_enabled" valuePropName="checked" tooltip="关闭后该服务意图不会被识别与执行。">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={activeSlot ? "编辑槽位模板" : "新增槽位模板"}
        open={slotOpen}
        onCancel={() => {
          setSlotOpen(false);
          setActiveSlot(null);
        }}
        onOk={handleSaveSlot}
        confirmLoading={saveSlotMutation.isPending}
        width={820}
      >
        <Form form={slotForm} layout="vertical">
          <Form.Item
            label="槽位 Key"
            name="slot_key"
            rules={[{ required: true }]}
            tooltip="槽位唯一标识，建议英文下划线命名。"
          >
            <Input placeholder="例如 item_name / quantity / allow_entry" />
          </Form.Item>
          <Form.Item label="槽位名称" name="slot_name" rules={[{ required: true }]} tooltip="面向运营的中文名称。">
            <Input />
          </Form.Item>
          <Form.Item label="数据类型" name="slot_type" rules={[{ required: true }]} tooltip="决定槽位值的解析与校验方式。">
            <Select
              options={Object.entries(slotTypeLabels).map(([value, label]) => ({
                value,
                label,
              }))}
            />
          </Form.Item>
          <Form.Item label="默认值" name="default_value" tooltip="用户未明确提供时可使用的默认值。">
            <Input />
          </Form.Item>
          <Form.Item label="枚举值" name="enum_options" tooltip="适用于单选/多选槽位，每行一个可选项。">
            <Input.TextArea rows={3} placeholder="每行一个枚举值" />
          </Form.Item>
          <Form.Item label="校验规则" name="validation_rules" tooltip="每行一条规则，用于限制槽位值格式。">
            <Input.TextArea rows={3} placeholder="每行一条规则" />
          </Form.Item>
          <Form.Item
            label="缺槽追问话术"
            name="follow_up_prompt"
            rules={[{ required: true }]}
            tooltip="该槽位缺失时向用户追问的话术。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item
            label="歧义澄清话术"
            name="clarify_prompt"
            rules={[{ required: true }]}
            tooltip="用户回答不清晰时的澄清话术。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item
            label="确认展示名称"
            name="confirm_label"
            rules={[{ required: true }]}
            tooltip="确认话术中展示给用户的字段名。"
          >
            <Input />
          </Form.Item>
          <Form.Item label="允许多值" name="is_multi_value" valuePropName="checked" tooltip="允许同一槽位收集多个值。">
            <Switch />
          </Form.Item>
          <Form.Item
            label="允许模型猜测"
            name="allow_llm_guess"
            valuePropName="checked"
            tooltip="开启后可由模型根据上下文补全该槽位。"
          >
            <Switch />
          </Form.Item>
          <Form.Item label="启用状态" name="is_enabled" valuePropName="checked" tooltip="关闭后该槽位模板不参与绑定与执行。">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={activeBinding ? "编辑槽位绑定" : "新增槽位绑定"}
        open={bindingOpen}
        onCancel={() => {
          setBindingOpen(false);
          setActiveBinding(null);
        }}
        onOk={handleSaveBinding}
        confirmLoading={saveBindingMutation.isPending}
        width={760}
      >
        <Form form={bindingForm} layout="vertical">
          <Form.Item
            label="服务意图"
            name="service_intent_id"
            rules={[{ required: true }]}
            tooltip="选择需要绑定槽位的服务意图。"
          >
            <Select
              options={(serviceIntentsQuery.data?.items ?? []).map((item) => ({
                value: item.id,
                label: `${item.intent_name} (${item.intent_code})`,
              }))}
            />
          </Form.Item>
          <Form.Item
            label="槽位模板"
            name="slot_id"
            rules={[{ required: true }]}
            tooltip="选择要绑定到该服务的槽位模板。"
          >
            <Select
              options={(slotsQuery.data?.items ?? []).map((item) => ({
                value: item.id,
                label: `${item.slot_name} (${item.slot_key})`,
              }))}
            />
          </Form.Item>
          <Form.Item
            label="展示顺序"
            name="display_order"
            rules={[{ required: true }]}
            tooltip="槽位在提问与确认中的顺序，数字越小越靠前。"
          >
            <InputNumber min={1} max={99} style={{ width: "100%" }} />
          </Form.Item>
          <Form.Item label="覆盖默认值" name="override_default_value" tooltip="覆盖槽位模板默认值，仅对当前绑定生效。">
            <Input />
          </Form.Item>
          <Form.Item label="覆盖追问话术" name="override_follow_up_prompt" tooltip="覆盖槽位模板中的缺槽追问话术。">
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item label="覆盖澄清话术" name="override_clarify_prompt" tooltip="覆盖槽位模板中的歧义澄清话术。">
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item label="覆盖校验规则" name="override_validation_rules" tooltip="覆盖槽位模板校验规则，每行一条。">
            <Input.TextArea rows={3} placeholder="每行一条规则" />
          </Form.Item>
          <Form.Item label="是否必填" name="is_required" valuePropName="checked" tooltip="开启后该槽位必须收集成功才能执行。">
            <Switch />
          </Form.Item>
          <Form.Item label="启用状态" name="is_enabled" valuePropName="checked" tooltip="关闭后该绑定不会生效。">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={activeItem ? "编辑物品" : "新增物品"}
        open={itemOpen}
        onCancel={() => {
          setItemOpen(false);
          setActiveItem(null);
        }}
        onOk={handleSaveItem}
        confirmLoading={saveItemMutation.isPending}
        width={760}
      >
        <Form form={itemForm} layout="vertical">
          <Form.Item label="物品名称" name="item_name" rules={[{ required: true }]} tooltip="送物场景中的标准物品名称。">
            <Input />
          </Form.Item>
          <Form.Item label="别称" name="aliases" tooltip="每行一个别称，用于匹配用户不同表达。">
            <Input.TextArea rows={3} placeholder="每行一个别称" />
          </Form.Item>
          <Form.Item
            label="引导话术（可选）"
            name="guide_script"
            tooltip="命中物品时先提醒用户自查位置，再决定是否继续送物。"
          >
            <Input.TextArea rows={2} placeholder="例如：吹风机一般在衣柜/洗手台下方，您可先看一下，没有我再帮您安排送物。" />
          </Form.Item>
          <Form.Item
            label="引导触发策略"
            name="guide_trigger_mode"
            initialValue="first_hit_always"
            extra="首次命中必触发：即使用户已说数量也先提醒；仅缺少数量时触发：和旧逻辑一致。"
            tooltip="控制引导话术的触发时机。"
          >
            <Select options={itemGuideTriggerModeOptions} />
          </Form.Item>
          <Form.Item
            label="可选值（可选）"
            name="option_values"
            tooltip="每行一个候选规格（如5号/7号电池），用于二次澄清。"
          >
            <Input.TextArea rows={3} placeholder="每行一个可选值，例如：5号电池 / 7号电池" />
          </Form.Item>
          <Form.Item noStyle dependencies={["option_values"]}>
            {({ getFieldValue }) => {
              const values = splitLines(getFieldValue("option_values"));
              if (!values.length) {
                return null;
              }

              return (
                <Form.Item
                  label="可选值话术（可编辑）"
                  name="option_prompt"
                  tooltip="可使用 {options} 变量注入可选值列表"
                >
                  <Input.TextArea rows={2} placeholder="例如：我们有{options}，请问您要哪一种？" />
                </Form.Item>
              );
            }}
          </Form.Item>
          <Form.Item
            label="默认数量"
            name="default_quantity"
            rules={[{ required: true }]}
            tooltip="用户未说数量时采用的默认值。"
          >
            <InputNumber min={1} max={99} style={{ width: "100%" }} />
          </Form.Item>
          <Form.Item
            label="最大数量"
            name="max_quantity"
            rules={[{ required: true }]}
            tooltip="超出该数量会触发超量话术，不再直接确认。"
          >
            <InputNumber min={1} max={99} style={{ width: "100%" }} />
          </Form.Item>
          <Form.Item
            label="超量播报话术"
            name="over_limit_script"
            rules={[{ required: true }]}
            tooltip="用户请求数量超限时返回的话术。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item
            label="缺货播报话术"
            name="out_of_stock_script"
            rules={[{ required: true }]}
            tooltip="库存不足或缺货时返回的话术。"
          >
            <Input.TextArea rows={2} />
          </Form.Item>
          <Form.Item label="启用状态" name="is_enabled" valuePropName="checked" tooltip="关闭后该物品不会被识别和推荐。">
            <Switch />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  );
}
