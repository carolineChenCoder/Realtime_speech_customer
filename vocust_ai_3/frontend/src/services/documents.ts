import { httpClient } from "./http";
import type {
  DocumentContentRecord,
  DocumentChunkTagDeleteSource,
  DocumentChunkTagLlmLabelResponse,
  DocumentChunkTagListResponse,
  DocumentChunkTagRecord,
  DocumentListResponse,
  DocumentRecord,
} from "../types/document";
import type {
  DraftBatchPublishPayload,
  DraftBatchPublishResponse,
  DraftListResponse,
  DraftPayload,
  DraftRecord,
} from "../types/draft";
import type { QARecord } from "../types/knowledge";

export async function fetchDocuments() {
  const response = await httpClient.get<DocumentListResponse>("/knowledge/documents");
  return response.data;
}

export async function uploadDocument(file: File) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await httpClient.post<DocumentRecord>("/knowledge/documents/upload", formData, {
    // 文档上传与预览处理可能超过默认 10 秒超时
    timeout: 120000,
  });
  return response.data;
}

export async function importDocumentFromUrl(url: string) {
  const response = await httpClient.post<DocumentRecord>(
    "/knowledge/documents/import-url",
    { url },
    {
      timeout: 120000,
    }
  );
  return response.data;
}

export async function extractDocument(documentId: string) {
  const response = await httpClient.post<DraftListResponse>(
    `/knowledge/documents/${documentId}/extract`,
    undefined,
    {
      // 文档提取可能触发模型抽取与多轮清洗，耗时可能超过默认 10 秒。
      timeout: 120000,
    }
  );
  return response.data;
}

export async function fetchDocumentContent(documentId: string) {
  const response = await httpClient.get<DocumentContentRecord>(
    `/knowledge/documents/${documentId}/content`
  );
  return response.data;
}

export async function updateDocumentContent(documentId: string, content: string) {
  const response = await httpClient.put<DocumentContentRecord>(
    `/knowledge/documents/${documentId}/content`,
    { content }
  );
  return response.data;
}

export async function cleanDocumentContentByLlm(documentId: string) {
  const response = await httpClient.post<DocumentContentRecord>(
    `/knowledge/documents/${documentId}/clean-by-llm`,
    undefined,
    {
      timeout: 180000,
    }
  );
  return response.data;
}

export async function fetchDocumentChunkTags(documentId: string) {
  const response = await httpClient.get<DocumentChunkTagListResponse>(
    `/knowledge/documents/${documentId}/chunk-tags`
  );
  return response.data;
}

export async function updateDocumentChunkTags(documentId: string, chunkId: string, tags: string[]) {
  const response = await httpClient.put<DocumentChunkTagRecord>(
    `/knowledge/documents/${documentId}/chunk-tags/${chunkId}`,
    { tags }
  );
  return response.data;
}

export async function llmLabelDocumentChunkTags(documentId: string, overwrite = true) {
  const response = await httpClient.post<DocumentChunkTagLlmLabelResponse>(
    `/knowledge/documents/${documentId}/chunk-tags/llm-label`,
    { overwrite },
    {
      // 片段级大模型打标会遍历整篇文档片段，耗时可能明显高于默认 10 秒。
      timeout: 180000,
    }
  );
  return response.data;
}

export async function deleteDocumentChunkTag(
  documentId: string,
  chunkId: string,
  source: DocumentChunkTagDeleteSource,
  tag: string
) {
  const response = await httpClient.post<DocumentChunkTagRecord>(
    `/knowledge/documents/${documentId}/chunk-tags/${chunkId}/delete-tag`,
    { source, tag }
  );
  return response.data;
}

export async function deleteDocument(documentId: string) {
  await httpClient.delete(`/knowledge/documents/${documentId}`);
}

export async function fetchDrafts() {
  const response = await httpClient.get<DraftListResponse>("/knowledge/drafts");
  return response.data;
}

export async function updateDraft(draftId: string, payload: DraftPayload) {
  const response = await httpClient.put<DraftRecord>(`/knowledge/drafts/${draftId}`, payload);
  return response.data;
}

export async function publishDraft(draftId: string) {
  const response = await httpClient.post<QARecord>(`/knowledge/drafts/${draftId}/publish`);
  return response.data;
}

export async function publishDraftsBatch(payload: DraftBatchPublishPayload) {
  const response = await httpClient.post<DraftBatchPublishResponse>("/knowledge/drafts/publish-batch", payload);
  return response.data;
}

export async function deleteDraft(draftId: string) {
  await httpClient.delete(`/knowledge/drafts/${draftId}`);
}
