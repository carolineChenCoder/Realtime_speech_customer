import axios from "axios";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Button,
  Card,
  Col,
  Form,
  Input,
  InputNumber,
  Modal,
  Popconfirm,
  Row,
  Select,
  Space,
  Table,
  Tabs,
  Tag,
  Typography,
  Tooltip,
  message,
} from "antd";
import { useEffect, useMemo, useState, type MouseEvent } from "react";

import { useAuth } from "../features/auth/AuthContext";
import {
  deleteDocumentChunkTag,
  cleanDocumentContentByLlm,
  deleteDocument,
  deleteDraft,
  extractDocument,
  fetchDocumentChunkTags,
  fetchDocumentContent,
  fetchDocuments,
  fetchDrafts,
  importDocumentFromUrl,
  llmLabelDocumentChunkTags,
  publishDraft,
  publishDraftsBatch,
  updateDraft,
  updateDocumentChunkTags,
  updateDocumentContent,
  uploadDocument,
} from "../services/documents";
import { createIntent, deleteIntent, fetchIntents } from "../services/intents";
import {
  createQAPair,
  deactivateQAPair,
  deleteQAPair,
  fetchQAPairs,
  publishQAPair,
  updateQAPair,
} from "../services/knowledge";
import type {
  DocumentChunkTagDeleteSource,
  DocumentChunkTagRecord,
  DocumentContentRecord,
  DocumentRecord,
} from "../types/document";
import type { DraftPayload, DraftRecord } from "../types/draft";
import type { IntentPayload, IntentRecord } from "../types/intent";
import type { QAPayload, QARecord } from "../types/knowledge";

function splitLines(value?: string) {
  if (!value) {
    return [];
  }

  return value
    .split("\n")
    .map((item) => item.trim())
    .filter(Boolean);
}

function splitTagInput(value?: string) {
  if (!value) {
    return [];
  }

  return value
    .split(/[\n,，;；、]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

type ChunkTagFilterMode =
  | "all"
  | "auto_non_empty"
  | "auto_empty"
  | "manual_non_empty"
  | "manual_empty"
  | "effective_non_empty";

const answerModeOptions = [
  { value: "rewrite_by_llm", label: "大模型改写" },
  { value: "fixed_script", label: "固定话术" },
];

const answerModeLabels: Record<string, string> = {
  rewrite_by_llm: "大模型改写",
  fixed_script: "固定话术",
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

const qaCategoryOptions = [
  { value: "consultation", label: "咨询类" },
  { value: "transfer", label: "转接类" },
];

const qaCategoryLabels: Record<string, string> = {
  consultation: "咨询类",
  transfer: "转接类",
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

const knowledgeStatusLabels: Record<string, string> = {
  draft: "草稿",
  published: "已发布",
  inactive: "已失效",
};

const draftStatusLabels: Record<string, string> = {
  pending_review: "待审核",
  published: "已发布",
  deleted: "已删除",
};

const knowledgeQATabKeys = {
  consultation: "consultation_qa",
  transfer: "transfer_qa",
} as const;

type KnowledgePageMode = "all" | "consultation" | "transfer";

interface KnowledgePageProps {
  mode?: KnowledgePageMode;
}

function isTransferQA(item: QARecord) {
  if (item.qa_category === "transfer") {
    return true;
  }
  if (item.qa_category === "consultation") {
    return false;
  }
  // Backward compatibility: if qa_category is absent in historical data, fallback to transfer-target hints.
  if (item.transfer_target_name?.trim() || item.transfer_target_number?.trim() || item.work_order_type_id?.trim()) {
    return true;
  }

  const transferHints = ["转接", "转人工", "人工客服", "真人客服", "转宾客", "转客服", "前台接线"];
  return transferHints.some((token) => item.question.includes(token));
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

function getErrorMessage(error: unknown, fallback: string) {
  if (axios.isAxiosError(error)) {
    if (error.code === "ECONNABORTED") {
      return `${fallback}：请求超时，请稍后重试。`;
    }
    const detail = error.response?.data?.detail;

    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
  }

  return fallback;
}

function escapeRegExp(value: string) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function matchesQuestionAndAnswer(
  record: Pick<QARecord, "question" | "standard_answer"> | Pick<DraftRecord, "question" | "standard_answer">,
  keyword: string
) {
  const normalizedKeyword = keyword.trim().toLocaleLowerCase();
  if (!normalizedKeyword) {
    return true;
  }

  return (
    record.question.toLocaleLowerCase().includes(normalizedKeyword) ||
    record.standard_answer.toLocaleLowerCase().includes(normalizedKeyword)
  );
}

export function KnowledgePage({ mode = "all" }: KnowledgePageProps) {
  const canShowConsultationQA = mode === "all" || mode === "consultation";
  const canShowTransferQA = mode === "all" || mode === "transfer";
  const canShowDocumentsAndDrafts = mode === "all" || mode === "consultation";
  const canShowIntentsAndRoadmap = mode === "all";
  const queryClient = useQueryClient();
  const { currentHotel } = useAuth();
  const [messageApi, contextHolder] = message.useMessage();
  const [intentOpen, setIntentOpen] = useState(false);
  const [qaOpen, setQaOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [urlImportOpen, setUrlImportOpen] = useState(false);
  const [documentViewerOpen, setDocumentViewerOpen] = useState(false);
  const [chunkTagModalOpen, setChunkTagModalOpen] = useState(false);
  const [draftOpen, setDraftOpen] = useState(false);
  const [activeKnowledgeTab, setActiveKnowledgeTab] = useState<string>(() =>
    mode === "transfer" ? knowledgeQATabKeys.transfer : knowledgeQATabKeys.consultation
  );
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [importUrl, setImportUrl] = useState("");
  const [activeDocument, setActiveDocument] = useState<DocumentRecord | null>(null);
  const [activeChunkTagDocument, setActiveChunkTagDocument] = useState<DocumentRecord | null>(null);
  const [cleaningDocumentId, setCleaningDocumentId] = useState<string | null>(null);
  const [documentContent, setDocumentContent] = useState("");
  const [documentContentInitial, setDocumentContentInitial] = useState("");
  const [documentContentEdited, setDocumentContentEdited] = useState(false);
  const [documentSearchKeyword, setDocumentSearchKeyword] = useState("");
  const [documentSearchMatches, setDocumentSearchMatches] = useState<number[]>([]);
  const [activeDocumentSearchMatchIndex, setActiveDocumentSearchMatchIndex] = useState(0);
  const [documentEditorScrollTop, setDocumentEditorScrollTop] = useState(0);
  const [documentEditorScrollLeft, setDocumentEditorScrollLeft] = useState(0);
  const [chunkTagDrafts, setChunkTagDrafts] = useState<Record<string, string>>({});
  const [chunkTagSearchInput, setChunkTagSearchInput] = useState("");
  const [chunkTagSearchKeyword, setChunkTagSearchKeyword] = useState("");
  const [chunkTagFilterMode, setChunkTagFilterMode] = useState<ChunkTagFilterMode>("all");
  const [selectedChunkTagIds, setSelectedChunkTagIds] = useState<string[]>([]);
  const [chunkTagBatchInput, setChunkTagBatchInput] = useState("");
  const [batchChunkTagUpdating, setBatchChunkTagUpdating] = useState(false);
  const [activeDraft, setActiveDraft] = useState<DraftRecord | null>(null);
  const [activeQA, setActiveQA] = useState<QARecord | null>(null);
  const [selectedConsultationQAIds, setSelectedConsultationQAIds] = useState<string[]>([]);
  const [selectedTransferQAIds, setSelectedTransferQAIds] = useState<string[]>([]);
  const [selectedDraftIds, setSelectedDraftIds] = useState<string[]>([]);
  const [draftInlineEdits, setDraftInlineEdits] = useState<
    Record<string, Pick<DraftPayload, "question" | "standard_answer">>
  >({});
  const [editingDraftId, setEditingDraftId] = useState<string | null>(null);
  const [consultationSearchInput, setConsultationSearchInput] = useState("");
  const [consultationSearchKeyword, setConsultationSearchKeyword] = useState("");
  const [consultationPage, setConsultationPage] = useState(1);
  const [consultationPageSize, setConsultationPageSize] = useState(10);
  const [documentListSearchInput, setDocumentListSearchInput] = useState("");
  const [documentListSearchKeyword, setDocumentListSearchKeyword] = useState("");
  const [documentListPage, setDocumentListPage] = useState(1);
  const [documentListPageSize, setDocumentListPageSize] = useState(10);
  const [draftSearchInput, setDraftSearchInput] = useState("");
  const [draftSearchKeyword, setDraftSearchKeyword] = useState("");
  const [draftPage, setDraftPage] = useState(1);
  const [draftPageSize, setDraftPageSize] = useState(10);
  const [intentForm] = Form.useForm();
  const [qaForm] = Form.useForm();
  const [draftForm] = Form.useForm();

  const intentsQuery = useQuery({
    queryKey: ["intents", currentHotel?.code],
    queryFn: fetchIntents,
    enabled: canShowIntentsAndRoadmap && activeKnowledgeTab === "intents",
    staleTime: 60000,
    refetchOnWindowFocus: false,
  });
  const qaQuery = useQuery({
    queryKey: ["qa-pairs", currentHotel?.code],
    queryFn: fetchQAPairs,
    enabled:
      (canShowConsultationQA && activeKnowledgeTab === knowledgeQATabKeys.consultation) ||
      (canShowTransferQA && activeKnowledgeTab === knowledgeQATabKeys.transfer),
    staleTime: 60000,
    refetchOnWindowFocus: false,
  });
  const documentsQuery = useQuery({
    queryKey: ["documents", currentHotel?.code],
    queryFn: fetchDocuments,
    enabled: canShowDocumentsAndDrafts && activeKnowledgeTab === "documents",
    staleTime: 60000,
    refetchOnWindowFocus: false,
  });
  const draftsQuery = useQuery({
    queryKey: ["drafts", currentHotel?.code],
    queryFn: fetchDrafts,
    enabled: canShowDocumentsAndDrafts && activeKnowledgeTab === "drafts",
    staleTime: 60000,
    refetchOnWindowFocus: false,
  });

  const documentChunkTagsQuery = useQuery({
    queryKey: ["document-chunk-tags", currentHotel?.code, activeChunkTagDocument?.id],
    queryFn: () => fetchDocumentChunkTags(activeChunkTagDocument!.id),
    enabled: chunkTagModalOpen && !!activeChunkTagDocument?.id,
    staleTime: 30000,
    refetchOnWindowFocus: false,
  });

  useEffect(() => {
    setActiveKnowledgeTab(mode === "transfer" ? knowledgeQATabKeys.transfer : knowledgeQATabKeys.consultation);
  }, [mode]);

  useEffect(() => {
    const validDraftIds = new Set((draftsQuery.data?.items ?? []).map((item) => item.id));
    setSelectedDraftIds((prev) => prev.filter((id) => validDraftIds.has(id)));
    setEditingDraftId((prev) => (prev && validDraftIds.has(prev) ? prev : null));
    setDraftInlineEdits((prev) => {
      const nextEntries = Object.entries(prev).filter(([draftId]) => validDraftIds.has(draftId));
      return Object.fromEntries(nextEntries);
    });
  }, [draftsQuery.data?.items]);

  useEffect(() => {
    const validConsultationQAIds = new Set(
      (qaQuery.data?.items ?? []).filter((item) => !isTransferQA(item)).map((item) => item.id)
    );
    setSelectedConsultationQAIds((prev) => prev.filter((id) => validConsultationQAIds.has(id)));
  }, [qaQuery.data?.items]);

  useEffect(() => {
    const validTransferQAIds = new Set(
      (qaQuery.data?.items ?? []).filter((item) => isTransferQA(item)).map((item) => item.id)
    );
    setSelectedTransferQAIds((prev) => prev.filter((id) => validTransferQAIds.has(id)));
  }, [qaQuery.data?.items]);

  useEffect(() => {
    const validChunkIds = new Set((documentChunkTagsQuery.data?.items ?? []).map((item) => item.chunk_id));
    setSelectedChunkTagIds((prev) => prev.filter((id) => validChunkIds.has(id)));
  }, [documentChunkTagsQuery.data?.items]);

  const refreshData = async () => {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ["intents"] }),
      queryClient.invalidateQueries({ queryKey: ["qa-pairs"] }),
      queryClient.invalidateQueries({ queryKey: ["documents"] }),
      queryClient.invalidateQueries({ queryKey: ["drafts"] }),
    ]);
  };

  const loadDocumentContentIntoEditor = (payload: DocumentContentRecord) => {
    setDocumentContent(payload.content);
    setDocumentContentInitial(payload.content);
    setDocumentContentEdited(payload.is_edited);
    setDocumentEditorScrollTop(0);
    setDocumentEditorScrollLeft(0);
  };

  useEffect(() => {
    const keyword = documentSearchKeyword.trim();

    if (!keyword) {
      setDocumentSearchMatches([]);
      setActiveDocumentSearchMatchIndex(0);
      return;
    }

    const normalizedContent = documentContent.toLocaleLowerCase();
    const normalizedKeyword = keyword.toLocaleLowerCase();
    const nextMatches: number[] = [];
    let cursor = 0;

    while (cursor < normalizedContent.length) {
      const index = normalizedContent.indexOf(normalizedKeyword, cursor);
      if (index === -1) {
        break;
      }
      nextMatches.push(index);
      cursor = index + normalizedKeyword.length;
    }

    setDocumentSearchMatches(nextMatches);
    setActiveDocumentSearchMatchIndex((prev) => {
      if (!nextMatches.length) {
        return 0;
      }
      return Math.min(prev, nextMatches.length - 1);
    });
  }, [documentContent, documentSearchKeyword]);

  const createIntentMutation = useMutation({
    mutationFn: createIntent,
    onSuccess: async () => {
      messageApi.success("意图已创建");
      setIntentOpen(false);
      intentForm.resetFields();
      await refreshData();
    },
  });

  const deleteIntentMutation = useMutation({
    mutationFn: deleteIntent,
    onSuccess: async () => {
      messageApi.success("意图已删除");
      await refreshData();
    },
  });

  const createQAMutation = useMutation({
    mutationFn: createQAPair,
    onSuccess: async () => {
      messageApi.success("问答已创建");
      setQaOpen(false);
      setActiveQA(null);
      qaForm.resetFields();
      await refreshData();
    },
  });

  const updateQAMutation = useMutation({
    mutationFn: ({ qaId, payload }: { qaId: string; payload: QAPayload }) => updateQAPair(qaId, payload),
    onSuccess: async () => {
      messageApi.success("问答已更新");
      setQaOpen(false);
      setActiveQA(null);
      qaForm.resetFields();
      await refreshData();
    },
  });

  const publishMutation = useMutation({
    mutationFn: publishQAPair,
    onSuccess: async () => {
      messageApi.success("问答已发布");
      await refreshData();
    },
  });

  const deactivateMutation = useMutation({
    mutationFn: deactivateQAPair,
    onSuccess: async () => {
      messageApi.success("问答已失效");
      await refreshData();
    },
  });

  const deleteQAMutation = useMutation({
    mutationFn: deleteQAPair,
    onSuccess: async () => {
      messageApi.success("问答已删除");
      await refreshData();
    },
  });

  const deleteQABatchMutation = useMutation({
    mutationFn: async (qaIds: string[]) => {
      const settled = await Promise.allSettled(
        qaIds.map(async (qaId) => {
          await deleteQAPair(qaId);
          return qaId;
        })
      );
      const failures = settled.flatMap((result, index) => {
        if (result.status === "fulfilled") {
          return [];
        }
        return [{
          id: qaIds[index],
          reason: getErrorMessage(result.reason, "删除失败"),
        }];
      });

      return {
        successCount: qaIds.length - failures.length,
        failureCount: failures.length,
        failures,
      };
    },
    onSuccess: async (data) => {
      if (data.failureCount > 0) {
        messageApi.warning(`批量删除完成：成功 ${data.successCount} 条，失败 ${data.failureCount} 条`);
      } else {
        messageApi.success(`已删除 ${data.successCount} 条问答`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }
      await refreshData();
    },
  });

  const publishQABatchMutation = useMutation({
    mutationFn: async (qaIds: string[]) => {
      const settled = await Promise.allSettled(
        qaIds.map(async (qaId) => {
          await publishQAPair(qaId);
          return qaId;
        })
      );
      const failures = settled.flatMap((result, index) => {
        if (result.status === "fulfilled") {
          return [];
        }
        return [{
          id: qaIds[index],
          reason: getErrorMessage(result.reason, "发布失败"),
        }];
      });

      return {
        successCount: qaIds.length - failures.length,
        failureCount: failures.length,
        failures,
      };
    },
    onSuccess: async (data) => {
      if (data.failureCount > 0) {
        messageApi.warning(`批量发布完成：成功 ${data.successCount} 条，失败 ${data.failureCount} 条`);
      } else {
        messageApi.success(`已发布 ${data.successCount} 条问答`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }
      await refreshData();
    },
  });

  const uploadMutation = useMutation({
    mutationFn: uploadDocument,
    onSuccess: async () => {
      messageApi.success("文档已上传");
      setUploadOpen(false);
      setSelectedFile(null);
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "文档上传失败"));
    },
  });

  const importUrlMutation = useMutation({
    mutationFn: importDocumentFromUrl,
    onSuccess: async () => {
      messageApi.success("网页知识已导入");
      setUrlImportOpen(false);
      setImportUrl("");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "网页导入失败"));
    },
  });

  const extractMutation = useMutation({
    mutationFn: extractDocument,
    onSuccess: async (data) => {
      messageApi.success(`已生成 ${data.total} 条草稿`);
      setSelectedDraftIds([]);
      setEditingDraftId(null);
      setDraftInlineEdits({});
      await refreshData();
    },
  });

  const deleteDocumentMutation = useMutation({
    mutationFn: deleteDocument,
    onSuccess: async () => {
      messageApi.success("文档已删除");
      await refreshData();
    },
  });

  const fetchDocumentContentMutation = useMutation({
    mutationFn: fetchDocumentContent,
    onSuccess: (data) => {
      loadDocumentContentIntoEditor(data);
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "文档内容加载失败"));
    },
  });

  const updateDocumentContentMutation = useMutation({
    mutationFn: ({ documentId, content }: { documentId: string; content: string }) =>
      updateDocumentContent(documentId, content),
    onSuccess: async (data) => {
      loadDocumentContentIntoEditor(data);
      messageApi.success("文档内容已保存");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "文档内容保存失败"));
    },
  });

  const cleanDocumentByLlmMutation = useMutation({
    mutationFn: cleanDocumentContentByLlm,
    onSuccess: async (data, documentId) => {
      if (activeDocument?.id === documentId) {
        loadDocumentContentIntoEditor(data);
      }
      messageApi.success("文档大模型清洗完成");
      await refreshData();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "文档大模型清洗失败"));
    },
  });

  const updateChunkTagsMutation = useMutation({
    mutationFn: ({ documentId, chunkId, tags }: { documentId: string; chunkId: string; tags: string[] }) =>
      updateDocumentChunkTags(documentId, chunkId, tags),
    onSuccess: async (_payload, variables) => {
      messageApi.success("片段标签已更新");
      await documentChunkTagsQuery.refetch();
      setChunkTagDrafts((prev) => {
        const { [variables.chunkId]: _removed, ...rest } = prev;
        return rest;
      });
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "片段标签更新失败"));
    },
  });

  const llmLabelChunkTagsMutation = useMutation({
    mutationFn: ({ documentId, overwrite }: { documentId: string; overwrite: boolean }) =>
      llmLabelDocumentChunkTags(documentId, overwrite),
    onSuccess: async (payload) => {
      if (payload.failed_chunks > 0) {
        messageApi.warning(
          `大模型打标完成：更新 ${payload.updated_chunks}/${payload.total_chunks}，失败 ${payload.failed_chunks}。`
        );
      } else {
        messageApi.success(`大模型打标完成：更新 ${payload.updated_chunks}/${payload.total_chunks}。`);
      }
      await documentChunkTagsQuery.refetch();
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "大模型打标失败"));
    },
  });

  const deleteChunkTagMutation = useMutation({
    mutationFn: ({
      documentId,
      chunkId,
      source,
      tag,
    }: {
      documentId: string;
      chunkId: string;
      source: DocumentChunkTagDeleteSource;
      tag: string;
    }) => deleteDocumentChunkTag(documentId, chunkId, source, tag),
    onSuccess: async (_payload, variables) => {
      messageApi.success(`已删除标签：${variables.tag}`);
      await documentChunkTagsQuery.refetch();
      setChunkTagDrafts((prev) => {
        const { [variables.chunkId]: _removed, ...rest } = prev;
        return rest;
      });
    },
    onError: (error) => {
      messageApi.error(getErrorMessage(error, "删除标签失败"));
    },
  });

  function handleCleanDocumentByLlm(documentId: string) {
    if (!documentId) {
      return;
    }

    if (cleanDocumentByLlmMutation.isPending) {
      if (cleaningDocumentId === documentId) {
        messageApi.info("该文档正在清洗中，请稍候。");
      } else {
        messageApi.warning("已有文档正在清洗，请稍候完成后再试。");
      }
      return;
    }

    setCleaningDocumentId(documentId);
    cleanDocumentByLlmMutation.mutate(documentId, {
      onSettled: () => {
        setCleaningDocumentId((current) => (current === documentId ? null : current));
      },
    });
  }

  function openChunkTagModal(record: DocumentRecord) {
    setActiveChunkTagDocument(record);
    setChunkTagModalOpen(true);
    setChunkTagDrafts({});
    setChunkTagSearchInput("");
    setChunkTagSearchKeyword("");
    setChunkTagFilterMode("all");
    setSelectedChunkTagIds([]);
    setChunkTagBatchInput("");
  }

  function closeChunkTagModal() {
    setChunkTagModalOpen(false);
    setActiveChunkTagDocument(null);
    setChunkTagDrafts({});
    setChunkTagSearchInput("");
    setChunkTagSearchKeyword("");
    setChunkTagFilterMode("all");
    setSelectedChunkTagIds([]);
    setChunkTagBatchInput("");
  }

  function getChunkTagDraft(record: DocumentChunkTagRecord) {
    if (Object.prototype.hasOwnProperty.call(chunkTagDrafts, record.chunk_id)) {
      return chunkTagDrafts[record.chunk_id];
    }
    return record.manual_tags.join("，");
  }

  function setChunkTagDraft(record: DocumentChunkTagRecord, value: string) {
    setChunkTagDrafts((prev) => ({ ...prev, [record.chunk_id]: value }));
  }

  function handleDeleteSingleChunkTag(
    record: DocumentChunkTagRecord,
    source: DocumentChunkTagDeleteSource,
    tag: string
  ) {
    if (!activeChunkTagDocument) {
      return;
    }
    deleteChunkTagMutation.mutate({
      documentId: activeChunkTagDocument.id,
      chunkId: record.chunk_id,
      source,
      tag,
    });
  }

  function renderDeletableChunkTags(
    record: DocumentChunkTagRecord,
    source: DocumentChunkTagDeleteSource,
    tags: string[],
    color?: string,
    showEmpty = true
  ) {
    if (!tags.length) {
      return showEmpty ? "-" : null;
    }
    return (
      <Space wrap>
        {tags.map((tag) => (
          <Tag
            color={color}
            closable
            key={`${source}-${record.chunk_id}-${tag}`}
            onClose={(event: MouseEvent<HTMLElement>) => {
              event.preventDefault();
              handleDeleteSingleChunkTag(record, source, tag);
            }}
          >
            {tag}
          </Tag>
        ))}
      </Space>
    );
  }

  async function applyBatchChunkTags(nextTags: string[]) {
    if (!activeChunkTagDocument) {
      return;
    }
    if (!selectedChunkTagIds.length) {
      messageApi.warning("请先选择要批量处理的片段。");
      return;
    }
    setBatchChunkTagUpdating(true);
    try {
      const settled = await Promise.allSettled(
        selectedChunkTagIds.map(async (chunkId) => updateDocumentChunkTags(activeChunkTagDocument.id, chunkId, nextTags))
      );
      const failures = settled.filter((item) => item.status === "rejected");
      if (!failures.length) {
        messageApi.success(`批量更新完成，共 ${selectedChunkTagIds.length} 个片段。`);
      } else if (failures.length === selectedChunkTagIds.length) {
        messageApi.error("批量更新失败，请稍后重试。");
      } else {
        messageApi.warning(
          `批量更新部分成功：成功 ${selectedChunkTagIds.length - failures.length}，失败 ${failures.length}。`
        );
      }
      await documentChunkTagsQuery.refetch();
      setChunkTagDrafts((prev) => {
        const next = { ...prev };
        for (const chunkId of selectedChunkTagIds) {
          delete next[chunkId];
        }
        return next;
      });
    } finally {
      setBatchChunkTagUpdating(false);
    }
  }

  const updateDraftMutation = useMutation({
    mutationFn: ({ draftId, payload }: { draftId: string; payload: DraftPayload }) =>
      updateDraft(draftId, payload),
    onSuccess: async () => {
      messageApi.success("草稿已更新");
      await refreshData();
    },
  });

  const publishDraftMutation = useMutation({
    mutationFn: publishDraft,
    onSuccess: async (_, draftId) => {
      messageApi.success("草稿已发布为正式问答");
      setSelectedDraftIds((prev) => prev.filter((id) => id !== draftId));
      setEditingDraftId((prev) => (prev === draftId ? null : prev));
      setDraftInlineEdits((prev) => {
        const { [draftId]: _removed, ...rest } = prev;
        return rest;
      });
      await refreshData();
    },
  });

  const publishDraftBatchMutation = useMutation({
    mutationFn: publishDraftsBatch,
    onSuccess: async (data) => {
      if (data.failure_count > 0) {
        messageApi.warning(`批量发布完成：成功 ${data.success_count} 条，失败 ${data.failure_count} 条`);
      } else {
        messageApi.success(`已批量发布 ${data.success_count} 条草稿`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.draft_id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }

      setSelectedDraftIds([]);
      setEditingDraftId(null);
      setDraftInlineEdits({});
      await refreshData();
    },
  });

  const deleteDraftMutation = useMutation({
    mutationFn: deleteDraft,
    onSuccess: async (_, draftId) => {
      messageApi.success("草稿已删除");
      setSelectedDraftIds((prev) => prev.filter((id) => id !== draftId));
      setEditingDraftId((prev) => (prev === draftId ? null : prev));
      setDraftInlineEdits((prev) => {
        const { [draftId]: _removed, ...rest } = prev;
        return rest;
      });
      await refreshData();
    },
  });

  const deleteDraftBatchMutation = useMutation({
    mutationFn: async (draftIds: string[]) => {
      const settled = await Promise.allSettled(
        draftIds.map(async (draftId) => {
          await deleteDraft(draftId);
          return draftId;
        })
      );
      const failures = settled.flatMap((result, index) => {
        if (result.status === "fulfilled") {
          return [];
        }
        return [{
          id: draftIds[index],
          reason: getErrorMessage(result.reason, "删除失败"),
        }];
      });

      return {
        successCount: draftIds.length - failures.length,
        failureCount: failures.length,
        failures,
      };
    },
    onSuccess: async (data) => {
      if (data.failureCount > 0) {
        messageApi.warning(`批量删除完成：成功 ${data.successCount} 条，失败 ${data.failureCount} 条`);
      } else {
        messageApi.success(`已删除 ${data.successCount} 条草稿`);
      }

      if (data.failures.length > 0) {
        const reasonPreview = data.failures
          .slice(0, 3)
          .map((item) => `${item.id}: ${item.reason}`)
          .join("；");
        messageApi.info(`失败示例：${reasonPreview}`);
      }

      const failedIdSet = new Set(data.failures.map((item) => item.id));
      setSelectedDraftIds(data.failures.map((item) => item.id));
      setEditingDraftId((prev) => (prev && failedIdSet.has(prev) ? prev : null));
      setDraftInlineEdits((prev) => {
        const nextEntries = Object.entries(prev).filter(([draftId]) => failedIdSet.has(draftId));
        return Object.fromEntries(nextEntries);
      });
      await refreshData();
    },
  });

  const intentColumns = useMemo(
    () => [
      { title: "意图名称", dataIndex: "intent_name" },
      { title: "类型", dataIndex: "intent_type" },
      { title: "处理器", dataIndex: "handler_type" },
      { title: "优先级", dataIndex: "priority" },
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
        render: (_: unknown, record: IntentRecord) => (
          <Popconfirm
            title="确认删除该意图？"
            onConfirm={() => deleteIntentMutation.mutate(record.id)}
          >
            <Button danger type="link">
              删除
            </Button>
          </Popconfirm>
        ),
      },
    ],
    [deleteIntentMutation]
  );

  const qaColumns = useMemo(
    () => [
      {
        title: "问题",
        dataIndex: "question",
        render: (value: string, record: QARecord) => (
          <Tooltip title={value}>
            <Button type="link" style={{ paddingInline: 0 }} onClick={() => openQAEditor(record)}>
              {value.length > 20 ? `${value.slice(0, 20)}...` : value}
            </Button>
          </Tooltip>
        ),
      },
      {
        title: "回复答案",
        dataIndex: "standard_answer",
        render: (value: string) => (
          <Tooltip title={value}>
            <Typography.Text>{value.length > 28 ? `${value.slice(0, 28)}...` : value}</Typography.Text>
          </Tooltip>
        ),
      },
      {
        title: "回复方式",
        dataIndex: "answer_mode",
        render: (value: string) => answerModeLabels[value] ?? value,
      },
      {
        title: "动作类型",
        dataIndex: "action_type",
        render: (value: string) => actionTypeLabels[value] ?? value,
      },
      {
        title: "生效信息",
        key: "validity_summary",
        render: (_: unknown, record: QARecord) => {
          const validityLabel = validityTypeLabels[record.validity_type] ?? record.validity_type;
          if (record.validity_type === "permanent") {
            return validityLabel;
          }

          const fromLabel = record.valid_from ? formatDateTime(record.valid_from) : "未设置开始";
          const toLabel = record.valid_to ? formatDateTime(record.valid_to) : "未设置结束";
          const summary = `${validityLabel}（${fromLabel} ~ ${toLabel}）`;

          return (
            <Tooltip title={summary}>
              <Typography.Text>{summary.length > 24 ? `${summary.slice(0, 24)}...` : summary}</Typography.Text>
            </Tooltip>
          );
        },
      },
      {
        title: "扩展配置",
        key: "extra_config",
        render: (_: unknown, record: QARecord) => {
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
          if (record.work_order_type_id) {
            pieces.push(`工单：${record.work_order_type_id}`);
          }

          if (!pieces.length) {
            return "-";
          }

          const summary = pieces.join("；");
          return (
            <Tooltip title={summary}>
              <Typography.Text>{summary.length > 24 ? `${summary.slice(0, 24)}...` : summary}</Typography.Text>
            </Tooltip>
          );
        },
      },
      {
        title: "状态",
        dataIndex: "status",
        render: (value: string) => {
          const color = value === "published" ? "green" : value === "inactive" ? "default" : "gold";
          return <Tag color={color}>{knowledgeStatusLabels[value] ?? value}</Tag>;
        },
      },
      {
        title: "标签",
        dataIndex: "tags",
        render: (tags: string[]) => (
          <Space wrap>
            {tags.slice(0, 2).map((tag) => (
              <Tag key={tag}>{tag}</Tag>
            ))}
            {tags.length > 2 ? <Tag>+{tags.length - 2}</Tag> : null}
          </Space>
        ),
      },
      {
        title: "操作",
        key: "actions",
        render: (_: unknown, record: QARecord) => (
          <Space wrap>
            <Button type="link" onClick={() => openQAEditor(record)}>
              编辑
            </Button>
            {record.status !== "published" ? (
              <Button type="link" onClick={() => publishMutation.mutate(record.id)}>
                发布
              </Button>
            ) : (
              <Button type="link" onClick={() => deactivateMutation.mutate(record.id)}>
                失效
              </Button>
            )}
            <Popconfirm
              title="确认删除该问答？"
              onConfirm={() => deleteQAMutation.mutate(record.id)}
            >
              <Button danger type="link">
                删除
              </Button>
            </Popconfirm>
          </Space>
        ),
      },
    ],
    [deactivateMutation, deleteQAMutation, publishMutation]
  );

  const transferQAColumns = useMemo(() => {
    const transferNumberColumn = {
      title: "转接号码",
      key: "transfer_target_number",
      render: (_: unknown, record: QARecord) => {
        const number = record.transfer_target_number?.trim();
        if (!number) {
          return "-";
        }
        return (
          <Tooltip title={number}>
            <Typography.Text>{number}</Typography.Text>
          </Tooltip>
        );
      },
    };

    const insertIndex = qaColumns.findIndex((column) => (column as { key?: string }).key === "extra_config");
    if (insertIndex < 0) {
      return [...qaColumns, transferNumberColumn];
    }

    return [
      ...qaColumns.slice(0, insertIndex),
      transferNumberColumn,
      ...qaColumns.slice(insertIndex),
    ];
  }, [qaColumns]);

  const documentColumns = useMemo(
    () => [
      { title: "文档名称", dataIndex: "document_name" },
      { title: "类型", dataIndex: "document_type" },
      {
        title: "解析状态",
        dataIndex: "parse_status",
        render: (value: string) => {
          const color = value === "extracted" ? "green" : value === "failed" ? "red" : "blue";
          return <Tag color={color}>{value}</Tag>;
        },
      },
      { title: "草稿数", dataIndex: "draft_count" },
      { title: "预览", dataIndex: "content_preview", ellipsis: true },
      {
        title: "操作",
        key: "actions",
        render: (_: unknown, record: DocumentRecord) => (
          <Space wrap>
            <Button type="link" onClick={() => openDocumentViewer(record)}>
              浏览文档
            </Button>
            <Button type="link" onClick={() => openChunkTagModal(record)}>
              标签管理
            </Button>
            <Button
              type="link"
              loading={cleanDocumentByLlmMutation.isPending && cleaningDocumentId === record.id}
              disabled={cleanDocumentByLlmMutation.isPending && cleaningDocumentId !== record.id}
              onClick={() => handleCleanDocumentByLlm(record.id)}
            >
              大模型清洗
            </Button>
            <Button type="link" onClick={() => extractMutation.mutate(record.id)}>
              提取草稿
            </Button>
            <Popconfirm
              title="确认删除该文档及其草稿？"
              onConfirm={() => deleteDocumentMutation.mutate(record.id)}
            >
              <Button danger type="link">
                删除
              </Button>
            </Popconfirm>
          </Space>
        ),
      },
    ],
    [
      cleanDocumentByLlmMutation,
      cleaningDocumentId,
      deleteDocumentMutation,
      extractMutation,
      openDocumentViewer,
    ]
  );

  const draftColumns = useMemo(
    () => [
      {
        title: "问题",
        dataIndex: "question",
        width: 300,
        render: (_: string, record: DraftRecord) => {
          const question = getDraftEditValue(record, "question");
          const isEditing = editingDraftId === record.id && record.status !== "published";
          if (isEditing) {
            return (
              <Input
                value={question}
                onChange={(event) => setDraftInlineField(record, "question", event.target.value)}
              />
            );
          }

          return (
            <Tooltip title={question}>
              <Typography.Text>{question.length > 24 ? `${question.slice(0, 24)}...` : question}</Typography.Text>
            </Tooltip>
          );
        },
      },
      {
        title: "回复答案",
        dataIndex: "standard_answer",
        width: 500,
        render: (_: string, record: DraftRecord) => {
          const answer = getDraftEditValue(record, "standard_answer");
          const isEditing = editingDraftId === record.id && record.status !== "published";
          if (isEditing) {
            return (
              <Input.TextArea
                value={answer}
                autoSize={{ minRows: 2, maxRows: 4 }}
                onChange={(event) => setDraftInlineField(record, "standard_answer", event.target.value)}
              />
            );
          }

          return (
            <Tooltip title={answer}>
              <Typography.Text>{answer.length > 34 ? `${answer.slice(0, 34)}...` : answer}</Typography.Text>
            </Tooltip>
          );
        },
      },
      {
        title: "来源文档",
        dataIndex: "source_document_name",
        width: 220,
        render: (value: string) => (
          <Tooltip title={value}>
            <Typography.Text>{value.length > 18 ? `${value.slice(0, 18)}...` : value}</Typography.Text>
          </Tooltip>
        ),
      },
      {
        title: "状态",
        dataIndex: "status",
        width: 100,
        render: (value: string) => (
          <Tag color={value === "published" ? "green" : value === "deleted" ? "default" : "gold"}>
            {draftStatusLabels[value] ?? value}
          </Tag>
        ),
      },
      {
        title: "标签",
        dataIndex: "tags",
        width: 160,
        render: (tags: string[]) => (
          <Space wrap>
            {tags.slice(0, 2).map((tag) => (
              <Tag key={tag}>{tag}</Tag>
            ))}
            {tags.length > 2 ? <Tag>+{tags.length - 2}</Tag> : null}
          </Space>
        ),
      },
      {
        title: "操作",
        key: "actions",
        width: 320,
        render: (_: unknown, record: DraftRecord) => (
          <Space wrap size={4}>
            {editingDraftId === record.id ? (
              <>
                <Tooltip title={hasDraftInlineChanges(record) ? "保存当前行编辑内容" : "当前行无变更"}>
                  <Button
                    type="link"
                    disabled={record.status === "published" || !hasDraftInlineChanges(record)}
                    onClick={() => handleSaveDraftInline(record)}
                  >
                    保存
                  </Button>
                </Tooltip>
                <Button
                  type="link"
                  disabled={record.status === "published"}
                  onClick={() => cancelDraftInlineEdit(record)}
                >
                  取消
                </Button>
              </>
            ) : (
              <Button
                type="link"
                disabled={record.status === "published"}
                onClick={() => startDraftInlineEdit(record)}
              >
                快速编辑
              </Button>
            )}
            <Button
              type="link"
              disabled={record.status === "published"}
              onClick={() => openDraftEditor(record)}
            >
              详情编辑
            </Button>
            <Button
              type="link"
              disabled={record.status === "published"}
              onClick={() => publishDraftMutation.mutate(record.id)}
            >
              发布
            </Button>
            <Popconfirm
              title="确认删除该草稿？"
              onConfirm={() => deleteDraftMutation.mutate(record.id)}
            >
              <Button danger type="link">
                删除
              </Button>
            </Popconfirm>
          </Space>
        ),
      },
    ],
    [
      cancelDraftInlineEdit,
      deleteDraftMutation,
      draftForm,
      editingDraftId,
      getDraftEditValue,
      handleSaveDraftInline,
      hasDraftInlineChanges,
      openDraftEditor,
      publishDraftMutation,
      setDraftInlineField,
      startDraftInlineEdit,
    ]
  );

  const consultationQAItems = useMemo(
    () => (qaQuery.data?.items ?? []).filter((item) => !isTransferQA(item)),
    [qaQuery.data?.items]
  );

  const filteredConsultationQAItems = useMemo(
    () => consultationQAItems.filter((item) => matchesQuestionAndAnswer(item, consultationSearchKeyword)),
    [consultationQAItems, consultationSearchKeyword]
  );

  const transferQAItems = useMemo(
    () => (qaQuery.data?.items ?? []).filter((item) => isTransferQA(item)),
    [qaQuery.data?.items]
  );

  const publishableConsultationQAIds = useMemo(
    () => filteredConsultationQAItems.filter((item) => item.status !== "published").map((item) => item.id),
    [filteredConsultationQAItems]
  );

  const publishableTransferQAIds = useMemo(
    () => transferQAItems.filter((item) => item.status !== "published").map((item) => item.id),
    [transferQAItems]
  );

  const draftItems = draftsQuery.data?.items ?? [];
  const documentItems = documentsQuery.data?.items ?? [];

  const filteredDocumentItems = useMemo(() => {
    const normalizedKeyword = documentListSearchKeyword.trim().toLocaleLowerCase("zh-CN");
    if (!normalizedKeyword) {
      return documentItems;
    }

    return documentItems.filter((item) =>
      [item.document_name, item.document_type, item.source_type, item.content_preview].some((value) =>
        value.toLocaleLowerCase("zh-CN").includes(normalizedKeyword)
      )
    );
  }, [documentItems, documentListSearchKeyword]);

  const draftStatusById = useMemo(
    () => new Map(draftItems.map((item) => [item.id, item.status])),
    [draftItems]
  );

  const selectedPendingDraftIds = useMemo(
    () => selectedDraftIds.filter((id) => draftStatusById.get(id) === "pending_review"),
    [selectedDraftIds, draftStatusById]
  );

  const filteredDraftItems = useMemo(
    () => draftItems.filter((item) => matchesQuestionAndAnswer(item, draftSearchKeyword)),
    [draftItems, draftSearchKeyword]
  );

  const chunkTagItems = documentChunkTagsQuery.data?.items ?? [];
  const filteredChunkTagItems = useMemo(() => {
    const normalizedKeyword = chunkTagSearchKeyword.trim().toLocaleLowerCase("zh-CN");
    return chunkTagItems.filter((item) => {
      if (chunkTagFilterMode === "auto_non_empty" && item.auto_tags.length === 0) {
        return false;
      }
      if (chunkTagFilterMode === "auto_empty" && item.auto_tags.length > 0) {
        return false;
      }
      if (chunkTagFilterMode === "manual_non_empty" && item.manual_tags.length === 0) {
        return false;
      }
      if (chunkTagFilterMode === "manual_empty" && item.manual_tags.length > 0) {
        return false;
      }
      if (chunkTagFilterMode === "effective_non_empty" && item.effective_tags.length === 0) {
        return false;
      }
      if (!normalizedKeyword) {
        return true;
      }
      const hitTexts = [
        item.content_preview,
        item.auto_tags.join(" "),
        item.llm_tags.join(" "),
        item.manual_tags.join(" "),
        item.effective_tags.join(" "),
      ]
        .join(" ")
        .toLocaleLowerCase("zh-CN");
      return hitTexts.includes(normalizedKeyword);
    });
  }, [chunkTagFilterMode, chunkTagItems, chunkTagSearchKeyword]);

  const chunkTagRowSelection = {
    selectedRowKeys: selectedChunkTagIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedChunkTagIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const draftRowSelection = {
    selectedRowKeys: selectedDraftIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedDraftIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const consultationRowSelection = {
    selectedRowKeys: selectedConsultationQAIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedConsultationQAIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const transferRowSelection = {
    selectedRowKeys: selectedTransferQAIds,
    onChange: (selectedRowKeys: Array<string | number | bigint>) => {
      setSelectedTransferQAIds(selectedRowKeys.map((item) => String(item)));
    },
  };

  const handleCreateIntent = async () => {
    const values = await intentForm.validateFields();
    const payload: IntentPayload = {
      intent_name: values.intent_name,
      intent_type: values.intent_type,
      description: values.description ?? null,
      example_utterances: splitLines(values.example_utterances),
      priority: values.priority,
      confidence_threshold: values.confidence_threshold,
      handler_type: values.handler_type,
      is_enabled: values.is_enabled ?? true,
    };
    createIntentMutation.mutate(payload);
  };

  function openCreateQA(mode: "consultation" | "transfer" = "consultation") {
    setActiveQA(null);
    qaForm.resetFields();
    qaForm.setFieldsValue({
      qa_category: mode,
      answer_mode: "rewrite_by_llm",
      action_type: mode === "transfer" ? "broadcast_and_manual" : "broadcast",
      validity_type: "permanent",
    });
    setQaOpen(true);
  }

  function openQAEditor(record: QARecord) {
    setActiveQA(record);
    qaForm.setFieldsValue({
      question: record.question,
      similar_questions: record.similar_questions.join("\n"),
      standard_answer: record.standard_answer,
      qa_category: record.qa_category,
      answer_mode: record.answer_mode,
      action_type: record.action_type,
      manual_transfer_round: record.manual_transfer_round ?? undefined,
      transfer_target_name: record.transfer_target_name ?? undefined,
      transfer_target_number: record.transfer_target_number ?? undefined,
      work_order_type_id: record.work_order_type_id ?? undefined,
      validity_type: record.validity_type,
      valid_from: formatDateTimeForInput(record.valid_from),
      valid_to: formatDateTimeForInput(record.valid_to),
      tags: record.tags.join("\n"),
    });
    setQaOpen(true);
  }

  function closeQAModal() {
    setQaOpen(false);
    setActiveQA(null);
    qaForm.resetFields();
  }

  async function handleSaveQA() {
    const values = await qaForm.validateFields();
    const payload: QAPayload = {
      question: values.question,
      similar_questions: splitLines(values.similar_questions),
      standard_answer: values.standard_answer,
      qa_category: values.qa_category,
      answer_mode: values.answer_mode,
      action_type: values.action_type,
      manual_transfer_round: values.manual_transfer_round ?? null,
      transfer_target_name: normalizeOptionalText(values.transfer_target_name),
      transfer_target_number: normalizeOptionalText(values.transfer_target_number),
      work_order_type_id: normalizeOptionalText(values.work_order_type_id),
      validity_type: values.validity_type,
      valid_from: values.valid_from ?? null,
      valid_to: values.valid_to ?? null,
      tags: splitLines(values.tags),
    };

    if (activeQA) {
      updateQAMutation.mutate({ qaId: activeQA.id, payload });
      return;
    }

    createQAMutation.mutate(payload);
  }

  const handleUploadDocument = async () => {
    if (!selectedFile) {
      messageApi.warning("请先选择文件");
      return;
    }

    uploadMutation.mutate(selectedFile);
  };

  const handleImportFromUrl = () => {
    const normalizedUrl = importUrl.trim();
    if (!normalizedUrl) {
      messageApi.warning("请输入网页地址");
      return;
    }
    importUrlMutation.mutate(normalizedUrl);
  };

  const isDocumentContentDirty =
    documentContent.trim() !== documentContentInitial.trim();

  const highlightedDocumentContentPreview = useMemo(() => {
    const keyword = documentSearchKeyword.trim();
    if (!keyword) {
      return null;
    }

    const pattern = new RegExp(`(${escapeRegExp(keyword)})`, "ig");
    const keywordLower = keyword.toLocaleLowerCase();
    const segments = documentContent.split(pattern);
    let matchOrder = -1;

    return segments.map((segment, index) => {
      if (segment.toLocaleLowerCase() === keywordLower) {
        matchOrder += 1;
        const isActiveMatch =
          documentSearchMatches.length > 0 &&
          matchOrder === activeDocumentSearchMatchIndex;
        return (
          <mark
            key={`highlight-${index}-${segment}`}
            style={{
              backgroundColor: isActiveMatch ? "#ffd400" : "#ffec3d",
              color: "transparent",
              paddingInline: 1,
              borderRadius: 2,
            }}
          >
            {segment}
          </mark>
        );
      }

      return <span key={`plain-${index}`}>{segment}</span>;
    });
  }, [
    activeDocumentSearchMatchIndex,
    documentContent,
    documentSearchKeyword,
    documentSearchMatches.length,
  ]);

  function openDocumentViewer(record: DocumentRecord) {
    setActiveDocument(record);
    setDocumentViewerOpen(true);
    setDocumentContent("");
    setDocumentContentInitial("");
    setDocumentContentEdited(false);
    setDocumentSearchKeyword("");
    setDocumentSearchMatches([]);
    setActiveDocumentSearchMatchIndex(0);
    setDocumentEditorScrollTop(0);
    setDocumentEditorScrollLeft(0);
    fetchDocumentContentMutation.mutate(record.id);
  }

  function closeDocumentViewer() {
    setDocumentViewerOpen(false);
    setActiveDocument(null);
    setDocumentContent("");
    setDocumentContentInitial("");
    setDocumentContentEdited(false);
    setDocumentSearchKeyword("");
    setDocumentSearchMatches([]);
    setActiveDocumentSearchMatchIndex(0);
    setDocumentEditorScrollTop(0);
    setDocumentEditorScrollLeft(0);
  }

  function handleSaveDocumentContent() {
    if (!activeDocument) {
      return;
    }

    if (!documentContent.trim()) {
      messageApi.warning("文档内容不能为空");
      return;
    }

    if (!isDocumentContentDirty) {
      messageApi.info("文档内容未修改");
      return;
    }

    updateDocumentContentMutation.mutate({
      documentId: activeDocument.id,
      content: documentContent,
    });
  }

  function focusDocumentSearchMatch(matchIndex: number) {
    if (!documentSearchMatches.length) {
      return;
    }

    const keyword = documentSearchKeyword.trim();
    if (!keyword) {
      return;
    }

    const normalizedIndex = ((matchIndex % documentSearchMatches.length) + documentSearchMatches.length) % documentSearchMatches.length;
    const start = documentSearchMatches[normalizedIndex];
    const end = start + keyword.length;
    const textarea = document.getElementById("knowledge-document-content-editor") as HTMLTextAreaElement | null;

    if (textarea) {
      textarea.focus();
      textarea.setSelectionRange(start, end);
      const ratio = start / Math.max(1, textarea.value.length);
      textarea.scrollTop = Math.max(0, (textarea.scrollHeight - textarea.clientHeight) * ratio);
      setDocumentEditorScrollTop(textarea.scrollTop);
      setDocumentEditorScrollLeft(textarea.scrollLeft);
    }

    setActiveDocumentSearchMatchIndex(normalizedIndex);
  }

  function handleSearchDocumentContent() {
    const keyword = documentSearchKeyword.trim();
    if (!keyword) {
      messageApi.warning("请输入要搜索的关键字");
      return;
    }

    if (!documentSearchMatches.length) {
      messageApi.info("未找到匹配内容");
      return;
    }

    focusDocumentSearchMatch(0);
  }

  function handleSearchPreviousMatch() {
    focusDocumentSearchMatch(activeDocumentSearchMatchIndex - 1);
  }

  function handleSearchNextMatch() {
    focusDocumentSearchMatch(activeDocumentSearchMatchIndex + 1);
  }

  function getDraftEditValue(
    record: DraftRecord,
    field: "question" | "standard_answer"
  ) {
    return draftInlineEdits[record.id]?.[field] ?? record[field];
  }

  function hasDraftInlineChanges(record: DraftRecord) {
    const draftEdit = draftInlineEdits[record.id];
    if (!draftEdit) {
      return false;
    }

    return (
      draftEdit.question.trim() !== record.question.trim() ||
      draftEdit.standard_answer.trim() !== record.standard_answer.trim()
    );
  }

  function setDraftInlineField(
    record: DraftRecord,
    field: "question" | "standard_answer",
    value: string
  ) {
    setDraftInlineEdits((prev) => {
      const base = prev[record.id] ?? {
        question: record.question,
        standard_answer: record.standard_answer,
      };
      const next = { ...base, [field]: value };
      const unchanged =
        next.question.trim() === record.question.trim() &&
        next.standard_answer.trim() === record.standard_answer.trim();

      if (unchanged) {
        const { [record.id]: _removed, ...rest } = prev;
        return rest;
      }

      return {
        ...prev,
        [record.id]: next,
      };
    });
  }

  function resetDraftInlineEdit(record: DraftRecord) {
    setDraftInlineEdits((prev) => {
      const { [record.id]: _removed, ...rest } = prev;
      return rest;
    });
  }

  function startDraftInlineEdit(record: DraftRecord) {
    if (record.status === "published") {
      return;
    }

    setEditingDraftId(record.id);
    setDraftInlineEdits((prev) => {
      if (prev[record.id]) {
        return prev;
      }

      return {
        ...prev,
        [record.id]: {
          question: record.question,
          standard_answer: record.standard_answer,
        },
      };
    });
  }

  function cancelDraftInlineEdit(record: DraftRecord) {
    resetDraftInlineEdit(record);
    setEditingDraftId((prev) => (prev === record.id ? null : prev));
  }

  function handleSaveDraftInline(record: DraftRecord) {
    const question = getDraftEditValue(record, "question").trim();
    const standardAnswer = getDraftEditValue(record, "standard_answer").trim();

    if (!question || !standardAnswer) {
      messageApi.warning("问题和标准答案不能为空");
      return;
    }

    const payload: DraftPayload = {
      question,
      standard_answer: standardAnswer,
      answer_mode: record.answer_mode,
      action_type: record.action_type,
      tags: record.tags,
    };

    updateDraftMutation.mutate(
      { draftId: record.id, payload },
      {
        onSuccess: () => {
          resetDraftInlineEdit(record);
          setEditingDraftId((prev) => (prev === record.id ? null : prev));
        },
      }
    );
  }

  const selectableDraftIds = (draftsQuery.data?.items ?? [])
    .filter((item) => item.status === "pending_review")
    .map((item) => item.id);

  function handleSelectAllPendingDrafts() {
    setSelectedDraftIds(selectableDraftIds);
  }

  function handlePublishSelectedDrafts() {
    if (!selectedPendingDraftIds.length) {
      messageApi.warning("请先选择待审核草稿");
      return;
    }

    publishDraftBatchMutation.mutate({ draft_ids: selectedPendingDraftIds });
  }

  function handlePublishAllPendingDrafts() {
    if (!selectableDraftIds.length) {
      messageApi.warning("当前没有可发布的待审核草稿");
      return;
    }

    publishDraftBatchMutation.mutate({ draft_ids: selectableDraftIds });
  }

  function handleSelectAllConsultationQAs() {
    setSelectedConsultationQAIds(filteredConsultationQAItems.map((item) => item.id));
  }

  function handleDeleteSelectedConsultationQAs() {
    if (!selectedConsultationQAIds.length) {
      messageApi.warning("请先选择需要删除的咨询问答");
      return;
    }

    deleteQABatchMutation.mutate(selectedConsultationQAIds);
  }

  function handleDeleteAllConsultationQAs() {
    if (!filteredConsultationQAItems.length) {
      messageApi.warning("当前没有可删除的咨询问答");
      return;
    }

    deleteQABatchMutation.mutate(filteredConsultationQAItems.map((item) => item.id));
  }

  function handlePublishAllConsultationQAs() {
    if (!publishableConsultationQAIds.length) {
      messageApi.warning("当前筛选结果中没有可发布的咨询问答");
      return;
    }
    publishQABatchMutation.mutate(publishableConsultationQAIds);
  }

  function handleSelectAllTransferQAs() {
    setSelectedTransferQAIds(transferQAItems.map((item) => item.id));
  }

  function handleDeleteSelectedTransferQAs() {
    if (!selectedTransferQAIds.length) {
      messageApi.warning("请先选择需要删除的转接问答");
      return;
    }

    deleteQABatchMutation.mutate(selectedTransferQAIds);
  }

  function handleDeleteAllTransferQAs() {
    if (!transferQAItems.length) {
      messageApi.warning("当前没有可删除的转接问答");
      return;
    }

    deleteQABatchMutation.mutate(transferQAItems.map((item) => item.id));
  }

  function handlePublishAllTransferQAs() {
    if (!publishableTransferQAIds.length) {
      messageApi.warning("当前没有可发布的转接问答");
      return;
    }
    publishQABatchMutation.mutate(publishableTransferQAIds);
  }

  function handleSelectAllVisibleDrafts() {
    setSelectedDraftIds(filteredDraftItems.map((item) => item.id));
  }

  function handleDeleteSelectedDrafts() {
    if (!selectedDraftIds.length) {
      messageApi.warning("请先选择需要删除的草稿");
      return;
    }

    deleteDraftBatchMutation.mutate(selectedDraftIds);
  }

  function handleDeleteAllVisibleDrafts() {
    if (!filteredDraftItems.length) {
      messageApi.warning("当前没有可删除的草稿");
      return;
    }

    deleteDraftBatchMutation.mutate(filteredDraftItems.map((item) => item.id));
  }

  function openDraftEditor(record: DraftRecord) {
    setActiveDraft(record);
    draftForm.setFieldsValue({
      question: record.question,
      standard_answer: record.standard_answer,
      answer_mode: record.answer_mode,
      action_type: record.action_type,
      tags: record.tags.join("\n"),
    });
    setDraftOpen(true);
  }

  function handleConsultationSearch() {
    setConsultationSearchKeyword(consultationSearchInput.trim());
    setConsultationPage(1);
  }

  function handleConsultationSearchReset() {
    setConsultationSearchInput("");
    setConsultationSearchKeyword("");
    setConsultationPage(1);
  }

  function handleDraftSearch() {
    setDraftSearchKeyword(draftSearchInput.trim());
    setDraftPage(1);
  }

  function handleDocumentListSearch() {
    setDocumentListSearchKeyword(documentListSearchInput.trim());
    setDocumentListPage(1);
  }

  function handleDocumentListSearchReset() {
    setDocumentListSearchInput("");
    setDocumentListSearchKeyword("");
    setDocumentListPage(1);
  }

  function handleDraftSearchReset() {
    setDraftSearchInput("");
    setDraftSearchKeyword("");
    setDraftPage(1);
  }

  function handleChunkTagSearch() {
    setChunkTagSearchKeyword(chunkTagSearchInput.trim());
  }

  function handleChunkTagSearchReset() {
    setChunkTagSearchInput("");
    setChunkTagSearchKeyword("");
    setChunkTagFilterMode("all");
    setSelectedChunkTagIds([]);
  }

  function handleSelectAllVisibleChunkTags() {
    setSelectedChunkTagIds(filteredChunkTagItems.map((item) => item.chunk_id));
  }

  async function handleBatchSaveChunkTags() {
    const tags = splitTagInput(chunkTagBatchInput);
    if (!tags.length) {
      messageApi.warning("请先输入至少一个要批量保存的标签。");
      return;
    }
    await applyBatchChunkTags(tags);
  }

  async function handleBatchClearChunkTags() {
    await applyBatchChunkTags([]);
  }

  const handleUpdateDraft = async () => {
    if (!activeDraft) {
      return;
    }

    const values = await draftForm.validateFields();
    const payload: DraftPayload = {
      question: values.question,
      standard_answer: values.standard_answer,
      answer_mode: values.answer_mode,
      action_type: values.action_type,
      tags: splitLines(values.tags),
    };
    updateDraftMutation.mutate(
      { draftId: activeDraft.id, payload },
      {
        onSuccess: () => {
          setDraftOpen(false);
          setActiveDraft(null);
          draftForm.resetFields();
        },
      }
    );
  };

  return (
    <div>
      {contextHolder}
      <Typography.Title level={2}>知识管理</Typography.Title>
      <Typography.Paragraph type="secondary">
        当前酒店：{currentHotel?.name ?? "未选择"}。
        {mode === "transfer"
          ? " 当前页面用于维护转接类配置（字段与咨询问答一致，不收集槽位）。"
          : mode === "consultation"
            ? " 当前页面用于维护咨询类配置（并支持文档与草稿运营）。"
            : " 当前阶段已支持开发态意图配置、咨询配置、转接配置、一键信息采集表导入、文档上传、问答草稿提取和发布。"}
      </Typography.Paragraph>

      <Card>
        <Tabs
          activeKey={activeKnowledgeTab}
          onChange={setActiveKnowledgeTab}
          items={[
            ...(canShowConsultationQA
              ? [{
              key: knowledgeQATabKeys.consultation,
              label: "咨询配置",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Space wrap>
                    <Button type="primary" onClick={() => openCreateQA("consultation")}>
                      新增咨询问答
                    </Button>
                  </Space>
                  <Space wrap size={[8, 8]}>
                    <Input
                      allowClear
                      value={consultationSearchInput}
                      onChange={(event) => setConsultationSearchInput(event.target.value)}
                      onPressEnter={handleConsultationSearch}
                      placeholder="按问题/答案搜索"
                      style={{ width: 320 }}
                    />
                    <Button onClick={handleConsultationSearch}>搜索</Button>
                    <Button onClick={handleConsultationSearchReset}>重置</Button>
                  </Space>
                  <Space wrap size={[8, 8]}>
                    <Button onClick={handleSelectAllConsultationQAs}>全选当前筛选</Button>
                    <Button
                      onClick={() => setSelectedConsultationQAIds([])}
                      disabled={!selectedConsultationQAIds.length}
                    >
                      清空选择
                    </Button>
                    <Popconfirm
                      title={`确认删除已选中的 ${selectedConsultationQAIds.length} 条咨询问答？`}
                      onConfirm={handleDeleteSelectedConsultationQAs}
                      disabled={!selectedConsultationQAIds.length}
                    >
                      <Button
                        danger
                        disabled={!selectedConsultationQAIds.length}
                        loading={deleteQABatchMutation.isPending}
                      >
                        批量删除已选
                      </Button>
                    </Popconfirm>
                    <Popconfirm
                      title={`确认一键删除当前筛选结果（共 ${filteredConsultationQAItems.length} 条）？`}
                      onConfirm={handleDeleteAllConsultationQAs}
                      disabled={!filteredConsultationQAItems.length}
                    >
                      <Button
                        danger
                        disabled={!filteredConsultationQAItems.length}
                        loading={deleteQABatchMutation.isPending}
                      >
                        一键全部删除
                      </Button>
                    </Popconfirm>
                    <Popconfirm
                      title={`确认一键发布当前筛选中全部未发布咨询问答（共 ${publishableConsultationQAIds.length} 条）？`}
                      onConfirm={handlePublishAllConsultationQAs}
                      disabled={!publishableConsultationQAIds.length}
                    >
                      <Button
                        disabled={!publishableConsultationQAIds.length}
                        loading={publishQABatchMutation.isPending}
                      >
                        一键全部发布
                      </Button>
                    </Popconfirm>
                  </Space>
                  <Typography.Text type="secondary">
                    仅展示“非转接”咨询问答。字段不变；点击“问题”可编辑完整配置。
                  </Typography.Text>
                  <Table
                    rowKey="id"
                    loading={qaQuery.isLoading}
                    dataSource={filteredConsultationQAItems}
                    columns={qaColumns}
                    rowSelection={consultationRowSelection}
                    pagination={{
                      current: consultationPage,
                      pageSize: consultationPageSize,
                      total: filteredConsultationQAItems.length,
                      showSizeChanger: true,
                      pageSizeOptions: ["10", "20", "50"],
                      showTotal: (total) => `共 ${total} 条`,
                      onChange: (page, pageSize) => {
                        setConsultationPage(page);
                        setConsultationPageSize(pageSize);
                      },
                    }}
                    size="middle"
                    scroll={{ x: 1320 }}
                  />
                </Space>
              ),
            }]
              : []),
            ...(canShowTransferQA
              ? [{
              key: knowledgeQATabKeys.transfer,
              label: "转接配置",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Space wrap>
                    <Button type="primary" onClick={() => openCreateQA("transfer")}>
                      新增转接规则
                    </Button>
                  </Space>
                  <Space wrap size={[8, 8]}>
                    <Button onClick={handleSelectAllTransferQAs}>全选全部</Button>
                    <Button onClick={() => setSelectedTransferQAIds([])} disabled={!selectedTransferQAIds.length}>
                      清空选择
                    </Button>
                    <Popconfirm
                      title={`确认删除已选中的 ${selectedTransferQAIds.length} 条转接问答？`}
                      onConfirm={handleDeleteSelectedTransferQAs}
                      disabled={!selectedTransferQAIds.length}
                    >
                      <Button
                        danger
                        disabled={!selectedTransferQAIds.length}
                        loading={deleteQABatchMutation.isPending}
                      >
                        批量删除已选
                      </Button>
                    </Popconfirm>
                    <Popconfirm
                      title={`确认一键删除全部转接问答（共 ${transferQAItems.length} 条）？`}
                      onConfirm={handleDeleteAllTransferQAs}
                      disabled={!transferQAItems.length}
                    >
                      <Button
                        danger
                        disabled={!transferQAItems.length}
                        loading={deleteQABatchMutation.isPending}
                      >
                        一键全部删除
                      </Button>
                    </Popconfirm>
                    <Popconfirm
                      title={`确认一键发布全部未发布转接问答（共 ${publishableTransferQAIds.length} 条）？`}
                      onConfirm={handlePublishAllTransferQAs}
                      disabled={!publishableTransferQAIds.length}
                    >
                      <Button
                        disabled={!publishableTransferQAIds.length}
                        loading={publishQABatchMutation.isPending}
                      >
                        一键全部发布
                      </Button>
                    </Popconfirm>
                  </Space>
                  <Typography.Text type="secondary">
                    仅展示“转接类”配置（如播报转人工、配置了第 N 次转人工、号码/工单配置）。
                  </Typography.Text>
                  <Table
                    rowKey="id"
                    loading={qaQuery.isLoading}
                    dataSource={transferQAItems}
                    columns={transferQAColumns}
                    rowSelection={transferRowSelection}
                    pagination={false}
                    size="middle"
                    scroll={{ x: 1440 }}
                  />
                </Space>
              ),
            }]
              : []),
            ...(canShowDocumentsAndDrafts
              ? [{
              key: "documents",
              label: "文档管理",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
	                  <Space wrap>
	                    <Button
	                      type="primary"
                      onClick={() => {
                        setSelectedFile(null);
                        setUploadOpen(true);
                      }}
                    >
                      上传文档
                    </Button>
                    <Button
                      onClick={() => {
                        setImportUrl("");
                        setUrlImportOpen(true);
                      }}
	                    >
	                      网页导入
	                    </Button>
	                  </Space>
	                  <Space wrap size={[8, 8]}>
	                    <Input
	                      allowClear
	                      value={documentListSearchInput}
	                      onChange={(event) => setDocumentListSearchInput(event.target.value)}
	                      onPressEnter={handleDocumentListSearch}
	                      placeholder="按文档名称 / 类型 / 内容摘要搜索"
	                      style={{ width: 360 }}
	                    />
	                    <Button onClick={handleDocumentListSearch}>搜索</Button>
	                    <Button onClick={handleDocumentListSearchReset}>重置</Button>
	                  </Space>
	                  <Table
	                    rowKey="id"
	                    loading={documentsQuery.isLoading}
	                    dataSource={filteredDocumentItems}
	                    columns={documentColumns}
	                    pagination={{
	                      current: documentListPage,
	                      pageSize: documentListPageSize,
	                      total: filteredDocumentItems.length,
	                      showSizeChanger: true,
	                      pageSizeOptions: ["10", "20", "50"],
	                      showTotal: (total) => `共 ${total} 条`,
	                      onChange: (page, pageSize) => {
	                        setDocumentListPage(page);
	                        setDocumentListPageSize(pageSize);
	                      },
	                    }}
	                  />
	                </Space>
	              ),
            },
            {
              key: "drafts",
              label: "草稿审核",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Typography.Text type="secondary">
                    列表默认展示问题与答案摘要；点击“快速编辑”可直接改写当前行，支持批量勾选和一键发布。
                  </Typography.Text>
                  <Space wrap size={[8, 8]}>
                    <Input
                      allowClear
                      value={draftSearchInput}
                      onChange={(event) => setDraftSearchInput(event.target.value)}
                      onPressEnter={handleDraftSearch}
                      placeholder="按问题/答案搜索"
                      style={{ width: 320 }}
                    />
                    <Button onClick={handleDraftSearch}>搜索</Button>
                    <Button onClick={handleDraftSearchReset}>重置</Button>
                  </Space>
                  <Space wrap size={[8, 8]}>
                    <Button onClick={handleSelectAllVisibleDrafts}>全选当前筛选</Button>
                    <Button onClick={handleSelectAllPendingDrafts}>全选待审核</Button>
                    <Button onClick={() => setSelectedDraftIds([])} disabled={!selectedDraftIds.length}>
                      清空选择
                    </Button>
                    <Popconfirm
                      title={`确认删除已选中的 ${selectedDraftIds.length} 条草稿？`}
                      onConfirm={handleDeleteSelectedDrafts}
                      disabled={!selectedDraftIds.length}
                    >
                      <Button
                        danger
                        disabled={!selectedDraftIds.length}
                        loading={deleteDraftBatchMutation.isPending}
                      >
                        批量删除已选
                      </Button>
                    </Popconfirm>
                    <Popconfirm
                      title={`确认一键删除当前筛选结果（共 ${filteredDraftItems.length} 条）？`}
                      onConfirm={handleDeleteAllVisibleDrafts}
                      disabled={!filteredDraftItems.length}
                    >
                      <Button
                        danger
                        disabled={!filteredDraftItems.length}
                        loading={deleteDraftBatchMutation.isPending}
                      >
                        一键全部删除
                      </Button>
                    </Popconfirm>
                    <Popconfirm
                      title={`确认发布已选中的 ${selectedPendingDraftIds.length} 条待审核草稿？`}
                      onConfirm={handlePublishSelectedDrafts}
                      disabled={!selectedPendingDraftIds.length}
                    >
                      <Button
                        type="primary"
                        disabled={!selectedPendingDraftIds.length}
                        loading={publishDraftBatchMutation.isPending}
                      >
                        批量发布已选待审核
                      </Button>
                    </Popconfirm>
                    <Popconfirm
                      title={`确认一键发布全部待审核草稿（共 ${selectableDraftIds.length} 条）？`}
                      onConfirm={handlePublishAllPendingDrafts}
                      disabled={!selectableDraftIds.length}
                    >
                      <Button
                        disabled={!selectableDraftIds.length}
                        loading={publishDraftBatchMutation.isPending}
                      >
                        一键发布全部待审核
                      </Button>
                    </Popconfirm>
                  </Space>
                  <Table
                    rowKey="id"
                    loading={draftsQuery.isLoading}
                    dataSource={filteredDraftItems}
                    columns={draftColumns}
                    rowSelection={draftRowSelection}
                    pagination={{
                      current: draftPage,
                      pageSize: draftPageSize,
                      total: filteredDraftItems.length,
                      showSizeChanger: true,
                      pageSizeOptions: ["10", "20", "50"],
                      showTotal: (total) => `共 ${total} 条`,
                      onChange: (page, pageSize) => {
                        setDraftPage(page);
                        setDraftPageSize(pageSize);
                      },
                    }}
                    size="middle"
                    scroll={{ x: 1480 }}
                  />
                </Space>
              ),
            }]
              : []),
            ...(canShowIntentsAndRoadmap
              ? [{
              key: "intents",
              label: "意图配置",
              children: (
                <Space direction="vertical" size="middle" style={{ width: "100%" }}>
                  <Button type="primary" onClick={() => setIntentOpen(true)}>
                    新增意图
                  </Button>
                  <Table
                    rowKey="id"
                    loading={intentsQuery.isLoading}
                    dataSource={intentsQuery.data?.items ?? []}
                    columns={intentColumns}
                    pagination={false}
                  />
                </Space>
              ),
            },
            {
              key: "roadmap",
              label: "后续模块",
              children: (
                <Space direction="vertical">
                  <Typography.Text>文档解析器接入 Docling：后续替换当前开发态规则提取</Typography.Text>
                  <Typography.Text>草稿与正式知识入库：待数据库联调后切换</Typography.Text>
                  <Typography.Text>咨询类文本测试与会话记录：已完成，继续补强正式检索与调试能力</Typography.Text>
                </Space>
              ),
            }]
              : []),
          ]}
        />
      </Card>

      <Modal
        title="新增意图"
        open={intentOpen}
        onCancel={() => setIntentOpen(false)}
        onOk={handleCreateIntent}
        confirmLoading={createIntentMutation.isPending}
      >
        <Form
          form={intentForm}
          layout="vertical"
          initialValues={{
            intent_type: "consultation",
            priority: 100,
            confidence_threshold: 70,
            handler_type: "consultation",
            is_enabled: true,
          }}
        >
          <Form.Item
            label="意图名称"
            name="intent_name"
            rules={[{ required: true }]}
            tooltip="用于配置与调试展示的意图名，建议使用业务可读名称。"
          >
            <Input />
          </Form.Item>
          <Form.Item
            label="意图类型"
            name="intent_type"
            rules={[{ required: true }]}
            tooltip="一级分类标签：咨询/服务/转接/人工/兜底。"
          >
            <Select
              options={[
                { value: "consultation", label: "咨询类" },
                { value: "service", label: "服务类" },
                { value: "transfer", label: "转接类" },
                { value: "manual", label: "人工类" },
                { value: "fallback", label: "兜底类" },
                { value: "custom", label: "自定义" },
              ]}
            />
          </Form.Item>
          <Form.Item label="描述" name="description" tooltip="配置备注，不直接参与匹配。">
            <Input.TextArea rows={3} />
          </Form.Item>
          <Form.Item label="示例语句" name="example_utterances" tooltip="每行一条示例表达，用于辅助识别该意图。">
            <Input.TextArea rows={4} placeholder="每行一条" />
          </Form.Item>
          <Form.Item label="优先级" name="priority" tooltip="当多个意图可能同时命中时用于排序。">
            <InputNumber min={1} max={999} style={{ width: "100%" }} />
          </Form.Item>
          <Form.Item
            label="置信度阈值"
            name="confidence_threshold"
            tooltip="低于该阈值的识别结果会被降级或兜底处理。"
          >
            <InputNumber min={1} max={100} style={{ width: "100%" }} />
          </Form.Item>
          <Form.Item
            label="处理器类型"
            name="handler_type"
            tooltip="决定该意图走哪条执行链路，例如 consultation/service/transfer。"
          >
            <Input />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title={activeQA ? "编辑问答" : "新增问答"}
        open={qaOpen}
        onCancel={closeQAModal}
        onOk={handleSaveQA}
        confirmLoading={createQAMutation.isPending || updateQAMutation.isPending}
        width={920}
      >
        <Form form={qaForm} layout="vertical">
          <Form.Item
            label="问题"
            name="question"
            rules={[{ required: true }]}
            tooltip="用户常见提问的标准写法。"
          >
            <Input placeholder="例如：wifi 密码是什么" />
          </Form.Item>
          <Form.Item label="相似问法" name="similar_questions" tooltip="每行一条近义表达，用于提升命中率。">
            <Input.TextArea rows={3} placeholder="每行一条" />
          </Form.Item>
          <Form.Item
            label="标准答案"
            name="standard_answer"
            rules={[{ required: true }]}
            tooltip="机器人回复依据；大模型改写也应围绕该答案。"
          >
            <Input.TextArea
              rows={4}
              placeholder="大模型回复必须基于这条标准答案改写，不能自由发挥"
            />
          </Form.Item>

          <Row gutter={16}>
            <Col span={12}>
              <Form.Item
                label="问答类别"
                name="qa_category"
                rules={[{ required: true }]}
                tooltip="用于区分咨询类与转接类问答。"
              >
                <Select options={qaCategoryOptions} />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item label="回复方式" name="answer_mode" tooltip="固定话术或大模型改写。">
                <Select options={answerModeOptions} />
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={12}>
              <Form.Item
                label="动作类型"
                name="action_type"
                tooltip="控制最终动作：仅播报、播报后转人工或播报后挂断。"
              >
                <Select options={actionTypeOptions} />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item
                label="工单类型id"
                name="work_order_type_id"
                tooltip="填写后可把该工单类型标识传给下游系统。"
              >
                <Input placeholder="例如：guest_service_ticket" />
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={12}>
              <Form.Item
                label="第 N 次转人工"
                name="manual_transfer_round"
                extra="为空表示不按咨询次数触发转人工"
                tooltip="达到指定咨询轮次后，可触发人工处理。"
              >
                <InputNumber min={1} style={{ width: "100%" }} />
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={12}>
              <Form.Item
                label="号码名称"
                name="transfer_target_name"
                extra="动作类型为播报转人工或配置了 N 次转人工时使用"
                tooltip="转接目标名称，例如前台、值班经理。"
              >
                <Input placeholder="例如：前台、值班经理" />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item label="号码" name="transfer_target_number" tooltip="转接分机号或外呼号码。">
                <Input placeholder="例如：8001" />
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={12}>
              <Form.Item label="答案有效期" name="validity_type" tooltip="控制该问答在什么时间段生效。">
                <Select options={validityTypeOptions} />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item noStyle dependencies={["validity_type"]}>
                {({ getFieldValue }) =>
                  getFieldValue("validity_type") === "permanent" ? (
                    <Typography.Text type="secondary">
                      当前为永久生效，无需配置开始和结束时间。
                    </Typography.Text>
                  ) : null
                }
              </Form.Item>
            </Col>
          </Row>

          <Row gutter={16}>
            <Col span={12}>
              <Form.Item
                label="答案有效期开始时间"
                name="valid_from"
                extra="固定时效或循环时效时建议填写"
                tooltip="该时间之前答案不生效。"
              >
                <Input type="datetime-local" />
              </Form.Item>
            </Col>
            <Col span={12}>
              <Form.Item
                label="答案有效期结束时间"
                name="valid_to"
                extra="永久生效可留空"
                tooltip="超过该时间后答案自动失效。"
              >
                <Input type="datetime-local" />
              </Form.Item>
            </Col>
          </Row>

          <Form.Item label="标签" name="tags" tooltip="每行一个标签，便于筛选和运营管理。">
            <Input.TextArea rows={2} placeholder="每行一个标签" />
          </Form.Item>
        </Form>
      </Modal>

      <Modal
        title="上传文档"
        open={uploadOpen}
        onCancel={() => {
          setUploadOpen(false);
          setSelectedFile(null);
        }}
        onOk={handleUploadDocument}
        confirmLoading={uploadMutation.isPending}
        destroyOnClose
      >
        <Space direction="vertical" style={{ width: "100%" }}>
          <Typography.Text type="secondary">
            当前阶段支持将文件保存到本地开发目录，并基于文本内容生成问答草稿。
          </Typography.Text>
          <input
            type="file"
            onClick={(event) => {
              // 允许用户重复选择同一个文件时仍触发 onChange
              event.currentTarget.value = "";
            }}
            onChange={(event) => {
              setSelectedFile(event.currentTarget.files?.[0] ?? null);
            }}
          />
          <Typography.Text>{selectedFile ? selectedFile.name : "尚未选择文件"}</Typography.Text>
        </Space>
      </Modal>

      <Modal
        title="网页导入"
        open={urlImportOpen}
        onCancel={() => {
          setUrlImportOpen(false);
          setImportUrl("");
        }}
        onOk={handleImportFromUrl}
        confirmLoading={importUrlMutation.isPending}
        okButtonProps={{ disabled: !importUrl.trim() }}
        destroyOnClose
      >
        <Space direction="vertical" style={{ width: "100%" }}>
          <Typography.Text type="secondary">
            输入公开网页地址后，系统会抓取页面正文并写入向量知识库，后续可直接做草稿提取。
          </Typography.Text>
          <Input
            value={importUrl}
            onChange={(event) => setImportUrl(event.target.value)}
            placeholder="例如：https://hotels.ctrip.com/hotels/1706857.html"
          />
        </Space>
      </Modal>

      <Modal
        title={activeDocument ? `浏览文档：${activeDocument.document_name}` : "浏览文档"}
        open={documentViewerOpen}
        onCancel={closeDocumentViewer}
        onOk={handleSaveDocumentContent}
        okText="保存修改"
        confirmLoading={updateDocumentContentMutation.isPending}
        okButtonProps={{
          disabled:
            fetchDocumentContentMutation.isPending ||
            updateDocumentContentMutation.isPending ||
            !documentContent.trim() ||
            !isDocumentContentDirty,
        }}
        width={980}
        destroyOnClose
      >
        <Space direction="vertical" size="small" style={{ width: "100%" }}>
          <Typography.Text type="secondary">
            支持在线查看和编辑文档内容。保存后，后续“提取草稿”将优先使用编辑后的内容。
          </Typography.Text>
          <Typography.Text type={documentContentEdited ? "success" : "secondary"}>
            {documentContentEdited ? "当前文档内容已编辑并覆盖原文档解析结果。" : "当前展示原始文档解析结果。"}
          </Typography.Text>
          <Space wrap size="small" style={{ width: "100%" }}>
            <Input
              allowClear
              value={documentSearchKeyword}
              placeholder="搜索文档内容关键字"
              style={{ width: 320 }}
              onChange={(event) => setDocumentSearchKeyword(event.target.value)}
              onPressEnter={handleSearchDocumentContent}
            />
            <Button onClick={handleSearchDocumentContent} disabled={!documentSearchKeyword.trim()}>
              搜索
            </Button>
            <Button onClick={handleSearchPreviousMatch} disabled={!documentSearchMatches.length}>
              上一个
            </Button>
            <Button onClick={handleSearchNextMatch} disabled={!documentSearchMatches.length}>
              下一个
            </Button>
            <Button
              loading={
                cleanDocumentByLlmMutation.isPending && !!activeDocument && cleaningDocumentId === activeDocument.id
              }
              disabled={
                !activeDocument ||
                fetchDocumentContentMutation.isPending ||
                (cleanDocumentByLlmMutation.isPending && cleaningDocumentId !== activeDocument.id)
              }
              onClick={() => {
                if (!activeDocument) {
                  return;
                }
                handleCleanDocumentByLlm(activeDocument.id);
              }}
            >
              大模型清洗当前文档
            </Button>
            <Typography.Text type="secondary">
              {documentSearchKeyword.trim()
                ? documentSearchMatches.length
                  ? `共 ${documentSearchMatches.length} 处，当前 ${activeDocumentSearchMatchIndex + 1}/${documentSearchMatches.length}`
                  : "未找到匹配内容"
                : "输入关键字后可定位到文档内容"}
            </Typography.Text>
          </Space>
          <div
            style={{
              position: "relative",
              width: "100%",
              border: "1px solid #d9d9d9",
              borderRadius: 6,
              background: "#fff",
            }}
          >
            {documentSearchKeyword.trim() && highlightedDocumentContentPreview ? (
              <div
                aria-hidden
                style={{
                  position: "absolute",
                  inset: 0,
                  overflow: "hidden",
                  pointerEvents: "none",
                  zIndex: 0,
                  borderRadius: 6,
                }}
              >
                <div
                  style={{
                    transform: `translate(${-documentEditorScrollLeft}px, ${-documentEditorScrollTop}px)`,
                    padding: "6px 10px",
                    whiteSpace: "pre-wrap",
                    lineHeight: 1.5715,
                    fontSize: 14,
                    fontFamily: "inherit",
                    wordBreak: "break-word",
                    color: "transparent",
                    minHeight: "100%",
                  }}
                >
                  {highlightedDocumentContentPreview}
                </div>
              </div>
            ) : null}
            <textarea
              id="knowledge-document-content-editor"
              value={documentContent}
              rows={20}
              placeholder={fetchDocumentContentMutation.isPending ? "正在加载文档内容..." : "暂无内容"}
              onChange={(event) => setDocumentContent(event.target.value)}
              disabled={fetchDocumentContentMutation.isPending}
              onScroll={(event) => {
                setDocumentEditorScrollTop(event.currentTarget.scrollTop);
                setDocumentEditorScrollLeft(event.currentTarget.scrollLeft);
              }}
              style={{
                position: "relative",
                zIndex: 1,
                width: "100%",
                border: "none",
                outline: "none",
                resize: "vertical",
                borderRadius: 6,
                padding: "6px 10px",
                fontSize: 14,
                lineHeight: 1.5715,
                fontFamily: "inherit",
                color: "rgba(0, 0, 0, 0.88)",
                background: "transparent",
                boxSizing: "border-box",
              }}
            />
          </div>
        </Space>
      </Modal>

      <Modal
        title={activeChunkTagDocument ? `片段标签管理：${activeChunkTagDocument.document_name}` : "片段标签管理"}
        open={chunkTagModalOpen}
        onCancel={closeChunkTagModal}
        footer={null}
        width={980}
        destroyOnClose
      >
        <Space direction="vertical" size="middle" style={{ width: "100%" }}>
          <Typography.Text type="secondary">
            自动标签由系统实体词提取生成；人工标签支持增删改，会参与 RAG 召回加权。多个标签可用逗号、顿号或换行分隔。
          </Typography.Text>
          <Space wrap size={[8, 8]}>
            <Input
              allowClear
              value={chunkTagSearchInput}
              onChange={(event) => setChunkTagSearchInput(event.target.value)}
              onPressEnter={handleChunkTagSearch}
              placeholder="按内容/标签搜索"
              style={{ width: 280 }}
            />
            <Button onClick={handleChunkTagSearch}>搜索</Button>
            <Button onClick={handleChunkTagSearchReset}>重置</Button>
            <Select
              value={chunkTagFilterMode}
              style={{ width: 220 }}
              onChange={(value) => setChunkTagFilterMode(value as ChunkTagFilterMode)}
              options={[
                { value: "all", label: "筛选：全部片段" },
                { value: "auto_non_empty", label: "筛选：有自动标签" },
                { value: "auto_empty", label: "筛选：无自动标签" },
                { value: "manual_non_empty", label: "筛选：有人工标签" },
                { value: "manual_empty", label: "筛选：无人工标签" },
                { value: "effective_non_empty", label: "筛选：有生效标签" },
              ]}
            />
          </Space>
          <Space wrap size={[8, 8]}>
            <Button onClick={handleSelectAllVisibleChunkTags}>全选当前筛选</Button>
            <Button onClick={() => setSelectedChunkTagIds([])} disabled={!selectedChunkTagIds.length}>
              清空选择
            </Button>
            <Button
              loading={llmLabelChunkTagsMutation.isPending}
              disabled={!activeChunkTagDocument}
              onClick={() => {
                if (!activeChunkTagDocument) {
                  return;
                }
                llmLabelChunkTagsMutation.mutate({
                  documentId: activeChunkTagDocument.id,
                  overwrite: true,
                });
              }}
            >
              大模型打标
            </Button>
            <Input
              allowClear
              value={chunkTagBatchInput}
              onChange={(event) => setChunkTagBatchInput(event.target.value)}
              placeholder="批量标签，支持逗号/顿号/换行"
              style={{ width: 260 }}
            />
            <Button
              type="primary"
              loading={batchChunkTagUpdating}
              disabled={!selectedChunkTagIds.length}
              onClick={handleBatchSaveChunkTags}
            >
              批量保存标签
            </Button>
            <Button
              loading={batchChunkTagUpdating}
              disabled={!selectedChunkTagIds.length}
              onClick={handleBatchClearChunkTags}
            >
              批量清空人工标签
            </Button>
            <Typography.Text type="secondary">
              已选 {selectedChunkTagIds.length} 项，当前筛选 {filteredChunkTagItems.length} / 全部 {chunkTagItems.length}
            </Typography.Text>
          </Space>
          <Table<DocumentChunkTagRecord>
            rowKey="chunk_id"
            loading={documentChunkTagsQuery.isLoading}
            dataSource={filteredChunkTagItems}
            rowSelection={chunkTagRowSelection}
            pagination={{
              pageSize: 8,
              showSizeChanger: true,
              pageSizeOptions: ["8", "16", "32"],
              showTotal: (total) => `共 ${total} 个片段`,
            }}
            scroll={{ x: 1200 }}
            columns={[
              {
                title: "片段",
                dataIndex: "chunk_index",
                width: 90,
                render: (value: number) => `#${value + 1}`,
              },
              {
                title: "内容预览",
                dataIndex: "content_preview",
                width: 300,
                render: (value: string) => (
                  <Tooltip title={value}>
                    <Typography.Text>{value}</Typography.Text>
                  </Tooltip>
                ),
              },
              {
                title: "自动标签",
                dataIndex: "auto_tags",
                width: 220,
                render: (tags: string[], record: DocumentChunkTagRecord) =>
                  renderDeletableChunkTags(record, "auto", tags),
              },
              {
                title: "大模型打标标签",
                dataIndex: "llm_tags",
                width: 240,
                render: (tags: string[], record: DocumentChunkTagRecord) =>
                  renderDeletableChunkTags(record, "llm", tags, "purple"),
              },
              {
                title: "人工标签",
                dataIndex: "manual_tags",
                width: 300,
                render: (_value: string[], record: DocumentChunkTagRecord) => (
                  <Space direction="vertical" size={6} style={{ width: "100%" }}>
                    {renderDeletableChunkTags(record, "manual", record.manual_tags, "gold", false)}
                    <Input.TextArea
                      autoSize={{ minRows: 2, maxRows: 4 }}
                      value={getChunkTagDraft(record)}
                      onChange={(event) => setChunkTagDraft(record, event.target.value)}
                      placeholder="例如：SPA，康体，水疗"
                    />
                    <Space>
                      <Button
                        type="primary"
                        size="small"
                        loading={updateChunkTagsMutation.isPending}
                        onClick={() => {
                          if (!activeChunkTagDocument) {
                            return;
                          }
                          updateChunkTagsMutation.mutate({
                            documentId: activeChunkTagDocument.id,
                            chunkId: record.chunk_id,
                            tags: splitTagInput(getChunkTagDraft(record)),
                          });
                        }}
                      >
                        保存标签
                      </Button>
                      <Button
                        size="small"
                        onClick={() => {
                          if (!activeChunkTagDocument) {
                            return;
                          }
                          setChunkTagDraft(record, "");
                          updateChunkTagsMutation.mutate({
                            documentId: activeChunkTagDocument.id,
                            chunkId: record.chunk_id,
                            tags: [],
                          });
                        }}
                      >
                        清空人工标签
                      </Button>
                    </Space>
                  </Space>
                ),
              },
              {
                title: "生效标签",
                dataIndex: "effective_tags",
                width: 240,
                render: (tags: string[], record: DocumentChunkTagRecord) =>
                  renderDeletableChunkTags(record, "effective", tags, "blue"),
              },
            ]}
          />
        </Space>
      </Modal>

      <Modal
        title="编辑草稿"
        open={draftOpen}
        onCancel={() => {
          setDraftOpen(false);
          setActiveDraft(null);
        }}
        onOk={handleUpdateDraft}
        confirmLoading={updateDraftMutation.isPending}
        width={760}
      >
        <Form form={draftForm} layout="vertical">
          <Form.Item label="问题" name="question" rules={[{ required: true }]} tooltip="草稿中的标准提问。">
            <Input />
          </Form.Item>
          <Form.Item
            label="标准答案"
            name="standard_answer"
            rules={[{ required: true }]}
            tooltip="草稿审核通过后会成为正式问答答案。"
          >
            <Input.TextArea rows={4} />
          </Form.Item>
          <Form.Item label="回答方式" name="answer_mode" tooltip="固定话术或大模型改写。">
            <Select
              options={[
                { value: "rewrite_by_llm", label: "大模型改写" },
                { value: "fixed_script", label: "固定话术" },
              ]}
            />
          </Form.Item>
          <Form.Item label="动作类型" name="action_type" tooltip="控制回复后的动作：播报/转人工/挂断。">
            <Select
              options={[
                { value: "broadcast", label: "播报" },
                { value: "broadcast_and_manual", label: "播报转人工" },
                { value: "broadcast_and_end", label: "播报挂断" },
              ]}
            />
          </Form.Item>
          <Form.Item label="标签" name="tags" tooltip="每行一个标签，用于检索和批量管理。">
            <Input.TextArea rows={2} placeholder="每行一个标签" />
          </Form.Item>
        </Form>
      </Modal>

    </div>
  );
}
