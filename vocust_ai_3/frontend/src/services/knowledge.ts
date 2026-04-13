import { httpClient } from "./http";
import type {
  CollectionImportResponse,
  QAImportResponse,
  QAListResponse,
  QAPayload,
  QARecord,
} from "../types/knowledge";

export async function fetchQAPairs() {
  const response = await httpClient.get<QAListResponse>("/knowledge/qa-pairs");
  return response.data;
}

export async function createQAPair(payload: QAPayload) {
  const response = await httpClient.post<QARecord>("/knowledge/qa-pairs", payload);
  return response.data;
}

export async function updateQAPair(qaId: string, payload: QAPayload) {
  const response = await httpClient.put<QARecord>(`/knowledge/qa-pairs/${qaId}`, payload);
  return response.data;
}

export async function importQAPairs(file: File) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await httpClient.post<QAImportResponse>("/knowledge/qa-pairs/import", formData, {
    headers: {
      "Content-Type": "multipart/form-data",
    },
  });
  return response.data;
}

function parseDownloadFilename(contentDisposition?: string) {
  if (!contentDisposition) {
    return "酒店行业信息采集表模版.xlsx";
  }

  const encodedMatch = contentDisposition.match(/filename\*=UTF-8''([^;]+)/i);
  if (encodedMatch?.[1]) {
    try {
      return decodeURIComponent(encodedMatch[1]);
    } catch {
      return encodedMatch[1];
    }
  }

  const plainMatch = contentDisposition.match(/filename=\"?([^\";]+)\"?/i);
  if (plainMatch?.[1]) {
    return plainMatch[1];
  }

  return "酒店行业信息采集表模版.xlsx";
}

export async function downloadCollectionTemplate() {
  const response = await httpClient.get<Blob>("/knowledge/collection-form/template", {
    responseType: "blob",
  });
  const blob = new Blob([response.data], {
    type:
      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
  });
  const fileName = parseDownloadFilename(response.headers["content-disposition"]);
  const objectUrl = window.URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = fileName;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.URL.revokeObjectURL(objectUrl);
}

export async function importCollectionForm(file: File) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await httpClient.post<CollectionImportResponse>(
    "/knowledge/collection-form/import",
    formData,
    {
      headers: {
        "Content-Type": "multipart/form-data",
      },
    }
  );
  return response.data;
}

export async function publishQAPair(qaId: string) {
  const response = await httpClient.post<QARecord>(`/knowledge/qa-pairs/${qaId}/publish`);
  return response.data;
}

export async function deactivateQAPair(qaId: string) {
  const response = await httpClient.post<QARecord>(`/knowledge/qa-pairs/${qaId}/deactivate`);
  return response.data;
}

export async function deleteQAPair(qaId: string) {
  await httpClient.delete(`/knowledge/qa-pairs/${qaId}`);
}
