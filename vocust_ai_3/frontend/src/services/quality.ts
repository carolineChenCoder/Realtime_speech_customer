import { httpClient } from "./http";
import type {
  ClusterConvertToDraftResponse,
  QualityTaskDetailRecord,
  QualityTaskListResponse,
  QualityTaskPayload,
  QualityTaskRecord,
  UncoveredClusterListResponse,
} from "../types/quality";

export async function fetchQualityTasks() {
  const response = await httpClient.get<QualityTaskListResponse>("/quality/tasks");
  return response.data;
}

export async function createQualityTask(payload: QualityTaskPayload) {
  const response = await httpClient.post<QualityTaskRecord>("/quality/tasks", payload);
  return response.data;
}

export async function fetchQualityTaskDetail(taskId: string) {
  const response = await httpClient.get<QualityTaskDetailRecord>(`/quality/tasks/${taskId}`);
  return response.data;
}

export async function fetchUncoveredClusters() {
  const response = await httpClient.get<UncoveredClusterListResponse>("/quality/clusters");
  return response.data;
}

export async function convertClusterToDraft(clusterId: string) {
  const response = await httpClient.post<ClusterConvertToDraftResponse>(
    `/quality/clusters/${clusterId}/convert-to-draft`
  );
  return response.data;
}
