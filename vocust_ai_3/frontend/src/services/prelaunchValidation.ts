import { httpClient } from "./http";
import type {
  BatchTestTaskDetail,
  BatchTestTaskListResponse,
} from "../types/prelaunchValidation";

function parseDownloadFilename(contentDisposition?: string) {
  if (!contentDisposition) {
    return "batch-test-result.xlsx";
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

  return "batch-test-result.xlsx";
}

export async function fetchBatchTestTasks() {
  const response = await httpClient.get<BatchTestTaskListResponse>("/prelaunch-validation/tasks");
  return response.data;
}

export async function uploadAndRunBatchTest(file: File) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await httpClient.post<BatchTestTaskDetail>(
    "/prelaunch-validation/tasks/upload-run",
    formData,
    {
      headers: {
        "Content-Type": "multipart/form-data",
      },
    }
  );
  return response.data;
}

export async function fetchBatchTestTaskDetail(taskId: string) {
  const response = await httpClient.get<BatchTestTaskDetail>(`/prelaunch-validation/tasks/${taskId}`);
  return response.data;
}

export async function exportBatchTestTaskResult(taskId: string) {
  const response = await httpClient.get<Blob>(`/prelaunch-validation/tasks/${taskId}/export`, {
    responseType: "blob",
  });

  const blob = new Blob([response.data], {
    type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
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
