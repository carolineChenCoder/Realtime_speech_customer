from fastapi import APIRouter, Depends, status

from app.api.context import get_hotel_code
from app.api.deps import get_current_user
from app.modules.quality.service import (
    convert_cluster_to_draft,
    create_quality_task,
    create_quality_task_async,
    get_quality_task_detail,
    list_quality_tasks,
    list_uncovered_clusters,
)
from app.schemas.auth import AuthUser
from app.schemas.quality import (
    ClusterConvertToDraftResponse,
    QualityTaskCreate,
    QualityTaskDetailRead,
    QualityTaskListResponse,
    QualityTaskRead,
    UncoveredClusterListResponse,
)

router = APIRouter()


@router.get("/tasks", response_model=QualityTaskListResponse)
async def get_quality_task_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QualityTaskListResponse:
    _ = current_user
    return list_quality_tasks(hotel_code)


@router.post("/tasks", response_model=QualityTaskRead, status_code=status.HTTP_201_CREATED)
async def create_quality_task_item(
    payload: QualityTaskCreate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QualityTaskRead:
    _ = current_user
    if payload.run_async:
        return create_quality_task_async(hotel_code, payload)
    return create_quality_task(hotel_code, payload)


@router.get("/tasks/{task_id}", response_model=QualityTaskDetailRead)
async def get_quality_task_detail_item(
    task_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QualityTaskDetailRead:
    _ = current_user
    return get_quality_task_detail(hotel_code, task_id)


@router.get("/clusters", response_model=UncoveredClusterListResponse)
async def get_uncovered_cluster_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> UncoveredClusterListResponse:
    _ = current_user
    return list_uncovered_clusters(hotel_code)


@router.post("/clusters/{cluster_id}/convert-to-draft", response_model=ClusterConvertToDraftResponse)
async def convert_uncovered_cluster_to_draft(
    cluster_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> ClusterConvertToDraftResponse:
    _ = current_user
    return convert_cluster_to_draft(hotel_code, cluster_id)
