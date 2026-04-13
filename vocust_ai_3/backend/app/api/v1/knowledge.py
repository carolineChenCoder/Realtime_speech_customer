from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from starlette.concurrency import run_in_threadpool
from urllib.parse import quote

from app.api.context import get_hotel_code
from app.api.deps import get_current_user
from app.modules.knowledge.service import (
    clean_document_content_by_llm,
    create_qa_pair,
    delete_document,
    delete_document_chunk_tag,
    delete_draft,
    delete_qa_pair,
    extract_document_drafts,
    get_document_content,
    get_collection_template_file,
    import_document_from_url,
    get_qa_pair,
    import_collection_form_from_excel,
    import_qa_pairs_from_excel,
    llm_label_document_chunk_tags,
    list_documents,
    list_document_chunk_tags,
    list_drafts,
    list_qa_pairs,
    publish_draft,
    publish_drafts_batch,
    set_qa_status,
    update_document_content,
    update_document_chunk_tags,
    update_draft,
    update_qa_pair,
    upload_document,
)
from app.schemas.auth import AuthUser
from app.schemas.knowledge import (
    CollectionImportResponse,
    DocumentContentRead,
    DocumentChunkTagListResponse,
    DocumentChunkTagLlmLabelPayload,
    DocumentChunkTagLlmLabelResponse,
    DocumentChunkTagRead,
    DocumentChunkTagDelete,
    DocumentChunkTagUpdate,
    DocumentContentUpdate,
    DocumentListResponse,
    DocumentRead,
    DocumentUrlImportPayload,
    DraftListResponse,
    DraftBatchPublishPayload,
    DraftBatchPublishResponse,
    DraftRead,
    DraftUpdate,
    QACreate,
    QAImportResponse,
    QAListResponse,
    QARead,
    QAUpdate,
    KnowledgeStatus,
)

router = APIRouter()


@router.get("/collection-form/template")
async def download_collection_form_template(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    _ = hotel_code
    file_name, content = get_collection_template_file()
    encoded_name = quote(file_name)
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": (
                f"attachment; filename=\"collection-form-template.xlsx\"; filename*=UTF-8''{encoded_name}"
            )
        },
    )


@router.post("/collection-form/import", response_model=CollectionImportResponse)
async def import_collection_form_items(
    file: UploadFile = File(...),
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> CollectionImportResponse:
    _ = current_user
    return await import_collection_form_from_excel(hotel_code, file)


@router.get("/documents", response_model=DocumentListResponse)
async def get_document_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentListResponse:
    _ = current_user
    return list_documents(hotel_code)


@router.post("/documents/upload", response_model=DocumentRead, status_code=status.HTTP_201_CREATED)
async def upload_document_item(
    file: UploadFile = File(...),
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentRead:
    _ = current_user
    return await upload_document(hotel_code, file)


@router.post("/documents/import-url", response_model=DocumentRead, status_code=status.HTTP_201_CREATED)
async def import_document_from_url_item(
    payload: DocumentUrlImportPayload,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentRead:
    _ = current_user
    return await run_in_threadpool(import_document_from_url, hotel_code, payload)


@router.post("/documents/{document_id}/extract", response_model=DraftListResponse)
async def extract_document_item(
    document_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DraftListResponse:
    _ = current_user
    return await run_in_threadpool(extract_document_drafts, hotel_code, document_id)


@router.get("/documents/{document_id}/content", response_model=DocumentContentRead)
async def get_document_content_item(
    document_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentContentRead:
    _ = current_user
    return get_document_content(hotel_code, document_id)


@router.get("/documents/{document_id}/chunk-tags", response_model=DocumentChunkTagListResponse)
async def get_document_chunk_tags_item(
    document_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentChunkTagListResponse:
    _ = current_user
    return list_document_chunk_tags(hotel_code, document_id)


@router.put("/documents/{document_id}/chunk-tags/{chunk_id}", response_model=DocumentChunkTagRead)
async def update_document_chunk_tags_item(
    document_id: str,
    chunk_id: str,
    payload: DocumentChunkTagUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentChunkTagRead:
    _ = current_user
    return update_document_chunk_tags(hotel_code, document_id, chunk_id, payload)


@router.post("/documents/{document_id}/chunk-tags/llm-label", response_model=DocumentChunkTagLlmLabelResponse)
async def llm_label_document_chunk_tags_item(
    document_id: str,
    payload: DocumentChunkTagLlmLabelPayload,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentChunkTagLlmLabelResponse:
    _ = current_user
    return await run_in_threadpool(llm_label_document_chunk_tags, hotel_code, document_id, payload)


@router.post("/documents/{document_id}/chunk-tags/{chunk_id}/delete-tag", response_model=DocumentChunkTagRead)
async def delete_document_chunk_tag_item(
    document_id: str,
    chunk_id: str,
    payload: DocumentChunkTagDelete,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentChunkTagRead:
    _ = current_user
    return delete_document_chunk_tag(hotel_code, document_id, chunk_id, payload)


@router.put("/documents/{document_id}/content", response_model=DocumentContentRead)
async def update_document_content_item(
    document_id: str,
    payload: DocumentContentUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentContentRead:
    _ = current_user
    return update_document_content(hotel_code, document_id, payload.content)


@router.post("/documents/{document_id}/clean-by-llm", response_model=DocumentContentRead)
async def clean_document_content_by_llm_item(
    document_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DocumentContentRead:
    _ = current_user
    return await run_in_threadpool(clean_document_content_by_llm, hotel_code, document_id)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document_item(
    document_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_document(hotel_code, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/drafts", response_model=DraftListResponse)
async def get_draft_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DraftListResponse:
    _ = current_user
    return list_drafts(hotel_code)


@router.put("/drafts/{draft_id}", response_model=DraftRead)
async def update_draft_item(
    draft_id: str,
    payload: DraftUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DraftRead:
    _ = current_user
    return update_draft(hotel_code, draft_id, payload)


@router.post("/drafts/publish-batch", response_model=DraftBatchPublishResponse)
async def publish_draft_batch_item(
    payload: DraftBatchPublishPayload,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> DraftBatchPublishResponse:
    _ = current_user
    return publish_drafts_batch(hotel_code, payload.draft_ids)


@router.post("/drafts/{draft_id}/publish", response_model=QARead)
async def publish_draft_item(
    draft_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QARead:
    _ = current_user
    return publish_draft(hotel_code, draft_id)


@router.delete("/drafts/{draft_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_draft_item(
    draft_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_draft(hotel_code, draft_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/qa-pairs", response_model=QAListResponse)
async def get_qa_pair_list(
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QAListResponse:
    _ = current_user
    return list_qa_pairs(hotel_code)


@router.post("/qa-pairs", response_model=QARead, status_code=status.HTTP_201_CREATED)
async def create_qa_pair_item(
    payload: QACreate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QARead:
    _ = current_user
    return create_qa_pair(hotel_code, payload)


@router.post("/qa-pairs/import", response_model=QAImportResponse)
async def import_qa_pair_items(
    file: UploadFile = File(...),
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QAImportResponse:
    _ = current_user
    return await import_qa_pairs_from_excel(hotel_code, file)


@router.get("/qa-pairs/{qa_id}", response_model=QARead)
async def get_qa_pair_item(
    qa_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QARead:
    _ = current_user
    return get_qa_pair(hotel_code, qa_id)


@router.put("/qa-pairs/{qa_id}", response_model=QARead)
async def update_qa_pair_item(
    qa_id: str,
    payload: QAUpdate,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QARead:
    _ = current_user
    return update_qa_pair(hotel_code, qa_id, payload)


@router.delete("/qa-pairs/{qa_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_qa_pair_item(
    qa_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> Response:
    _ = current_user
    delete_qa_pair(hotel_code, qa_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/qa-pairs/{qa_id}/publish", response_model=QARead)
async def publish_qa_pair_item(
    qa_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QARead:
    _ = current_user
    return set_qa_status(hotel_code, qa_id, KnowledgeStatus.PUBLISHED)


@router.post("/qa-pairs/{qa_id}/deactivate", response_model=QARead)
async def deactivate_qa_pair_item(
    qa_id: str,
    current_user: AuthUser = Depends(get_current_user),
    hotel_code: str = Depends(get_hotel_code),
) -> QARead:
    _ = current_user
    return set_qa_status(hotel_code, qa_id, KnowledgeStatus.INACTIVE)
