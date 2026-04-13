from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Response, UploadFile, status

from app.api.context import get_hotel_code
from app.api.deps import get_current_user
from app.modules.prelaunch_validation.service import (
    export_batch_test_task_result,
    get_batch_test_task_detail,
    list_batch_test_tasks,
    upload_and_run_batch_test,
)
from app.schemas.auth import AuthUser
from app.schemas.prelaunch_validation import BatchTestTaskDetailRead, BatchTestTaskListResponse

router = APIRouter()


@router.get("/tasks", response_model=BatchTestTaskListResponse)
async def get_batch_test_task_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> BatchTestTaskListResponse:
    _ = current_user
    return list_batch_test_tasks(hotel_code)


@router.post("/tasks/upload-run", response_model=BatchTestTaskDetailRead, status_code=status.HTTP_201_CREATED)
async def upload_and_run_batch_test_item(
    file: UploadFile = File(...),
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> BatchTestTaskDetailRead:
    _ = current_user
    return await upload_and_run_batch_test(hotel_code, file)


@router.get("/tasks/{task_id}", response_model=BatchTestTaskDetailRead)
async def get_batch_test_task_detail_item(
    task_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> BatchTestTaskDetailRead:
    _ = current_user
    return get_batch_test_task_detail(hotel_code, task_id)


@router.get("/tasks/{task_id}/export")
async def export_batch_test_task_result_item(
    task_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    file_name, content = export_batch_test_task_result(hotel_code, task_id)
    encoded_name = quote(file_name)
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}",
        },
    )

