from io import BytesIO
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi.testclient import TestClient
from openpyxl import Workbook

from app.main import app
from app.modules.knowledge import service as knowledge_service
from app.services.llm_gateway import DocumentTextCleanResult

client = TestClient(app)


def auth_headers(hotel_code: str = "demo-hotel") -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}", "X-Hotel-Code": hotel_code}


def _build_minimal_docx_bytes(paragraphs: list[str]) -> bytes:
    body = "".join(
        f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
        for text in paragraphs
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body>"
        "</w:document>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    stream = BytesIO()
    with ZipFile(stream, mode="w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml)
        archive.writestr("_rels/.rels", rels_xml)
        archive.writestr("word/document.xml", document_xml)

    stream.seek(0)
    return stream.getvalue()


def test_list_qa_pairs() -> None:
    response = client.get("/api/v1/knowledge/qa-pairs", headers=auth_headers())
    assert response.status_code == 200
    assert response.json()["total"] >= 1


def test_create_update_publish_and_delete_qa_pair() -> None:
    create_response = client.post(
        "/api/v1/knowledge/qa-pairs",
        headers=auth_headers(),
        json={
            "question": "早餐几点开始",
            "similar_questions": ["早餐时间", "几点有早餐"],
            "standard_answer": "早餐每天早上 7 点开始供应。",
            "answer_mode": "rewrite_by_llm",
            "action_type": "broadcast",
            "manual_transfer_round": None,
            "transfer_target_name": None,
            "transfer_target_number": None,
            "work_order_type_id": None,
            "validity_type": "permanent",
            "valid_from": None,
            "valid_to": None,
            "tags": ["早餐"],
        },
    )
    assert create_response.status_code == 201
    qa_id = create_response.json()["id"]

    update_response = client.put(
        f"/api/v1/knowledge/qa-pairs/{qa_id}",
        headers=auth_headers(),
        json={
            "question": "早餐几点开始",
            "similar_questions": ["早餐从几点开始", "早餐是几点到几点"],
            "standard_answer": "早餐在二楼，供应时间为每天早上 7 点到 10 点。",
            "answer_mode": "fixed_script",
            "action_type": "broadcast_and_manual",
            "manual_transfer_round": 2,
            "transfer_target_name": "前台",
            "transfer_target_number": "8001",
            "work_order_type_id": "breakfast_consultation",
            "validity_type": "fixed_time",
            "valid_from": "2026-04-02T07:00:00",
            "valid_to": "2026-04-02T10:00:00",
            "tags": ["早餐", "餐饮"],
        },
    )
    assert update_response.status_code == 200
    updated_payload = update_response.json()
    assert updated_payload["answer_mode"] == "fixed_script"
    assert updated_payload["action_type"] == "broadcast_and_manual"
    assert updated_payload["manual_transfer_round"] == 2
    assert updated_payload["transfer_target_name"] == "前台"
    assert updated_payload["transfer_target_number"] == "8001"
    assert updated_payload["work_order_type_id"] == "breakfast_consultation"
    assert updated_payload["validity_type"] == "fixed_time"
    assert updated_payload["valid_from"].startswith("2026-04-02T07:00:00")
    assert updated_payload["valid_to"].startswith("2026-04-02T10:00:00")

    publish_response = client.post(
        f"/api/v1/knowledge/qa-pairs/{qa_id}/publish",
        headers=auth_headers(),
    )
    assert publish_response.status_code == 200
    assert publish_response.json()["status"] == "published"

    delete_response = client.delete(
        f"/api/v1/knowledge/qa-pairs/{qa_id}",
        headers=auth_headers(),
    )
    assert delete_response.status_code == 204


def test_upload_extract_publish_draft_flow() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "faq.txt",
                "wifi 密码是多少：12345678\n早餐几点开始？\n早餐每天早上 7 点开始供应。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    extract_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/extract",
        headers=auth_headers(),
    )
    assert extract_response.status_code == 200
    assert extract_response.json()["total"] >= 1

    drafts_response = client.get("/api/v1/knowledge/drafts", headers=auth_headers())
    assert drafts_response.status_code == 200
    draft_id = next(
        item["id"]
        for item in drafts_response.json()["items"]
        if item["source_document_id"] == document_id
    )

    publish_response = client.post(
        f"/api/v1/knowledge/drafts/{draft_id}/publish",
        headers=auth_headers(),
    )
    assert publish_response.status_code == 200
    assert publish_response.json()["source_type"] == "document_extract"


def test_import_document_from_url_success(monkeypatch) -> None:
    class _FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self.headers = {"Content-Type": "text/html; charset=utf-8"}

        def read(self, _size: int = -1) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            _ = exc_type
            _ = exc
            _ = tb
            return None

    monkeypatch.setattr(
        knowledge_service.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("8.8.8.8", 0))],
    )
    monkeypatch.setattr(
        knowledge_service,
        "urlopen",
        lambda request, timeout=0: _FakeResponse(
            (
                "<html><head><title>携程酒店详情</title></head>"
                "<body><h1>酒店设施</h1><p>早餐时间：每天7:00-10:00。</p></body></html>"
            ).encode("utf-8")
        ),
    )
    monkeypatch.setattr(knowledge_service, "_build_bailian_embeddings", lambda _texts: None)

    import_response = client.post(
        "/api/v1/knowledge/documents/import-url",
        headers=auth_headers(),
        json={"url": "https://hotels.ctrip.com/hotels/1706857.html"},
    )
    assert import_response.status_code == 201
    payload = import_response.json()
    assert payload["source_type"] == "web_import"
    assert payload["document_type"] == "html"
    assert "早餐时间" in payload["content_preview"]

    content_response = client.get(
        f"/api/v1/knowledge/documents/{payload['id']}/content",
        headers=auth_headers(),
    )
    assert content_response.status_code == 200
    assert "早餐时间" in content_response.json()["content"]


def test_import_document_from_url_includes_detail_page_content(monkeypatch) -> None:
    class _FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self.headers = {"Content-Type": "text/html; charset=utf-8"}

        def read(self, _size: int = -1) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            _ = exc_type
            _ = exc
            _ = tb
            return None

    main_url = "https://hotels.ctrip.com/hotels/1706857.html"
    detail_url = "https://hotels.ctrip.com/hotel/detail-playground.html"
    payload_by_url = {
        main_url: (
            "<html><head><title>酒店官网</title></head>"
            "<body>"
            "<h1>欢迎入住</h1>"
            "<a href='/hotel/detail-playground.html'>查看详情</a>"
            "<a href='https://external.example.com/detail'>查看详情</a>"
            "</body></html>"
        ).encode("utf-8"),
        detail_url: (
            "<html><head><title>亲子设施详情</title></head>"
            "<body><p>儿童乐园开放时间为09:00-21:00，位于3层。</p></body></html>"
        ).encode("utf-8"),
    }

    def _fake_urlopen(request, timeout=0):  # noqa: ANN001
        _ = timeout
        url = getattr(request, "full_url", "")
        payload = payload_by_url.get(url)
        if payload is None:
            raise AssertionError(f"Unexpected URL: {url}")
        return _FakeResponse(payload)

    monkeypatch.setattr(
        knowledge_service.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("8.8.8.8", 0))],
    )
    monkeypatch.setattr(knowledge_service, "urlopen", _fake_urlopen)
    monkeypatch.setattr(knowledge_service, "_build_bailian_embeddings", lambda _texts: None)

    import_response = client.post(
        "/api/v1/knowledge/documents/import-url",
        headers=auth_headers(),
        json={"url": main_url},
    )
    assert import_response.status_code == 201
    payload = import_response.json()

    content_response = client.get(
        f"/api/v1/knowledge/documents/{payload['id']}/content",
        headers=auth_headers(),
    )
    assert content_response.status_code == 200
    content = content_response.json()["content"]
    assert "儿童乐园开放时间为09:00-21:00，位于3层。" in content
    assert "查看详情" not in content


def test_import_document_from_url_extracts_ctrip_embedded_state_content(monkeypatch) -> None:
    class _FakeResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self.headers = {"Content-Type": "text/html; charset=utf-8"}

        def read(self, _size: int = -1) -> bytes:
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            _ = exc_type
            _ = exc
            _ = tb
            return None

    main_url = "https://hotels.ctrip.com/hotels/1706857.html"
    html_payload = (
        "<html><head><title>携程酒店详情</title></head>"
        "<body>"
        "<h1>酒店简介</h1>"
        "<script>"
        "window.__INITIAL_STATE__ = "
        "{\"hotelInfo\":{\"name\":\"上海示例酒店\",\"policy\":\"可提供宝宝餐\","
        "\"facility\":[{\"title\":\"亲子乐园\",\"desc\":\"儿童乐园开放时间09:00-21:00\"}]}};"
        "</script>"
        "</body></html>"
    ).encode("utf-8")

    monkeypatch.setattr(
        knowledge_service.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("8.8.8.8", 0))],
    )
    monkeypatch.setattr(knowledge_service, "urlopen", lambda request, timeout=0: _FakeResponse(html_payload))
    monkeypatch.setattr(knowledge_service, "_build_bailian_embeddings", lambda _texts: None)

    import_response = client.post(
        "/api/v1/knowledge/documents/import-url",
        headers=auth_headers(),
        json={"url": main_url},
    )
    assert import_response.status_code == 201
    payload = import_response.json()

    content_response = client.get(
        f"/api/v1/knowledge/documents/{payload['id']}/content",
        headers=auth_headers(),
    )
    assert content_response.status_code == 200
    content = content_response.json()["content"]
    assert "儿童乐园开放时间09:00-21:00" in content
    assert "可提供宝宝餐" in content


def test_import_document_from_url_rejects_private_address() -> None:
    import_response = client.post(
        "/api/v1/knowledge/documents/import-url",
        headers=auth_headers(),
        json={"url": "http://127.0.0.1/internal"},
    )
    assert import_response.status_code == 400
    assert "不允许导入内网地址" in import_response.json()["detail"]


def test_get_and_update_document_content() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "content-edit.txt",
                "原始问题：原始答案",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    get_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/content",
        headers=auth_headers(),
    )
    assert get_response.status_code == 200
    get_payload = get_response.json()
    assert get_payload["document_id"] == document_id
    assert get_payload["is_edited"] is False
    assert "原始问题" in get_payload["content"]

    update_response = client.put(
        f"/api/v1/knowledge/documents/{document_id}/content",
        headers=auth_headers(),
        json={"content": "更新问题：更新答案\n"},
    )
    assert update_response.status_code == 200
    update_payload = update_response.json()
    assert update_payload["is_edited"] is True
    assert update_payload["content"] == "更新问题：更新答案"

    get_after_update_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/content",
        headers=auth_headers(),
    )
    assert get_after_update_response.status_code == 200
    get_after_update_payload = get_after_update_response.json()
    assert get_after_update_payload["is_edited"] is True
    assert get_after_update_payload["content"] == "更新问题：更新答案"


def test_clean_document_content_by_llm_success(monkeypatch) -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "clean-source.txt",
                "首页\n查看详情\n儿童乐园开放时间09:00-21:00\n点击展开",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    monkeypatch.setattr(
        knowledge_service,
        "clean_document_text_with_llm",
        lambda document_name, document_text: DocumentTextCleanResult(
            cleaned_text="【亲子设施】\n儿童乐园开放时间09:00-21:00。",
            provider="deepseek",
            model="deepseek-reasoner",
            strategy="deepseek_document_clean",
            error=None,
        ),
    )

    clean_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/clean-by-llm",
        headers=auth_headers(),
    )
    assert clean_response.status_code == 200
    payload = clean_response.json()
    assert payload["is_edited"] is True
    assert payload["content"] == "【亲子设施】\n儿童乐园开放时间09:00-21:00。"

    get_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/content",
        headers=auth_headers(),
    )
    assert get_response.status_code == 200
    assert get_response.json()["content"] == "【亲子设施】\n儿童乐园开放时间09:00-21:00。"
    assert get_response.json()["is_edited"] is True


def test_clean_document_content_by_llm_returns_error_when_no_change(monkeypatch) -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "clean-fallback.txt",
                "原始内容不变",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    monkeypatch.setattr(
        knowledge_service,
        "clean_document_text_with_llm",
        lambda document_name, document_text: DocumentTextCleanResult(
            cleaned_text=document_text,
            provider="deepseek",
            model="deepseek-reasoner",
            strategy="deepseek_error_fallback",
            error="missing_deepseek_api_key",
        ),
    )

    clean_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/clean-by-llm",
        headers=auth_headers(),
    )
    assert clean_response.status_code == 400
    assert "大模型清洗失败" in clean_response.json()["detail"]


def test_clean_document_content_by_llm_switches_to_rule_clean_when_llm_effect_is_weak(monkeypatch) -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "clean-weak-effect.txt",
                (
                    "携程\n"
                    "机票\n"
                    "酒店设施\n"
                    "儿童俱乐部\n"
                    "酒店简介\n"
                    "适合亲子度假\n"
                    "热门城市\n"
                    "北京酒店\n"
                ),
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    monkeypatch.setattr(
        knowledge_service,
        "clean_document_text_with_llm",
        lambda document_name, document_text: DocumentTextCleanResult(
            cleaned_text=document_text,
            provider="deepseek",
            model="deepseek-reasoner",
            strategy="deepseek_document_clean",
            error=None,
        ),
    )

    clean_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/clean-by-llm",
        headers=auth_headers(),
    )
    assert clean_response.status_code == 200
    payload = clean_response.json()
    assert payload["is_edited"] is True
    assert "酒店设施" in payload["content"]
    assert "儿童俱乐部" in payload["content"]
    assert "热门城市" not in payload["content"]
    assert "北京酒店" not in payload["content"]


def test_batch_publish_drafts() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "batch-faq.txt",
                "早餐几点开始：早餐每天早上 7 点开始供应。\n停车场怎么收费：住店客人可免费停车。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    extract_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/extract",
        headers=auth_headers(),
    )
    assert extract_response.status_code == 200
    extracted_items = extract_response.json()["items"]
    draft_ids = [item["id"] for item in extracted_items]

    batch_publish_response = client.post(
        "/api/v1/knowledge/drafts/publish-batch",
        headers=auth_headers(),
        json={"draft_ids": draft_ids},
    )
    assert batch_publish_response.status_code == 200
    payload = batch_publish_response.json()
    assert payload["success_count"] == len(draft_ids)
    assert payload["failure_count"] == 0
    assert len(payload["published_items"]) == len(draft_ids)

    repeat_response = client.post(
        "/api/v1/knowledge/drafts/publish-batch",
        headers=auth_headers(),
        json={"draft_ids": draft_ids},
    )
    assert repeat_response.status_code == 200
    repeat_payload = repeat_response.json()
    assert repeat_payload["success_count"] == 0
    assert repeat_payload["failure_count"] == len(draft_ids)
    assert all(item["reason"] == "already_published" for item in repeat_payload["failures"])


def test_upload_xlsx_preview_is_human_readable() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["问题", "标准答案"])
    worksheet.append(["停车场怎么收费", "住店客人可免费停车。"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "document-text.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_response.status_code == 201
    payload = upload_response.json()
    assert "停车场怎么收费" in payload["content_preview"]


def test_extract_document_drafts_from_xlsx_uses_structured_text_fallback() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["问题", "标准答案"])
    worksheet.append(["早餐几点开始", "早餐每天早上 7 点开始供应。"])
    worksheet.append(["停车场怎么收费", "住店客人可免费停车。"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "faq.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    extract_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/extract",
        headers=auth_headers(),
    )
    assert extract_response.status_code == 200
    payload = extract_response.json()
    assert payload["total"] >= 2
    assert any(item["question"] == "早餐几点开始" for item in payload["items"])
    assert any("免费停车" in item["standard_answer"] for item in payload["items"])


def test_extract_document_drafts_from_xlsx_returns_more_than_five_and_filters_sheet_header() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Sheet1"
    worksheet.append(["问题", "标准答案"])
    worksheet.append(["酒店的退房时间是？", "中午 12 点退房。"])
    worksheet.append(["早餐服务时间是？", "早餐 7 点到 10 点。"])
    worksheet.append(["健身房开放时间？", "健身房 24 小时开放。"])
    worksheet.append(["泳池开放时间？", "泳池 8 点到 22 点开放。"])
    worksheet.append(["温泉营业时间？", "周一至周五 13 点至 22 点，周末 10 点至 22 点。"])
    worksheet.append(["SPA 预约方式？", "请拨打前台电话预约。"])
    worksheet.append(["送物需要多久？", "通常 15 分钟内送达。"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "hotel-faq.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    extract_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/extract",
        headers=auth_headers(),
    )
    assert extract_response.status_code == 200
    payload = extract_response.json()

    assert payload["total"] >= 7
    assert not any(item["question"] == "工作表" for item in payload["items"])


def test_extract_document_drafts_from_xlsx_is_not_capped_at_fifty() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Sheet1"
    worksheet.append(["问题", "标准答案"])

    for index in range(1, 81):
        worksheet.append([f"测试问题{index}？", f"测试答案{index}"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "bulk-faq.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    extract_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/extract",
        headers=auth_headers(),
    )
    assert extract_response.status_code == 200
    payload = extract_response.json()

    assert payload["total"] >= 80
    assert not any(item["question"] == "工作表" for item in payload["items"])


def test_extract_answer_only_xlsx_generates_refined_questions() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Sheet1"
    worksheet.append(["回复答案"])
    worksheet.append(["酒店的退房时间是12:00，如果您房间没有额外费用需要支付，可以直接退房。"])
    worksheet.append(["早餐服务时间是早上 7 点到 10 点。"])
    worksheet.append(["酒店为住店客人提供免费停车服务。"])
    worksheet.append(["温泉位于养生馆，营业时间周一至周五13点至22点。"])
    worksheet.append(["现在帮您转接客房中心，请稍等。"])
    worksheet.append(["欢迎入住上海太阳岛度假酒店，酒店地址位于上海市青浦区朱家角镇沈太路2588号。"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "answer-only.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    extract_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/extract",
        headers=auth_headers(),
    )
    assert extract_response.status_code == 200
    payload = extract_response.json()

    assert payload["total"] >= 6
    assert any("什么时候" in item["question"] for item in payload["items"])
    assert any("在哪里" in item["question"] for item in payload["items"])
    assert any("转接客房中心" in item["question"] for item in payload["items"])
    assert not any(item["question"].startswith("酒店的退房时间是12:00") for item in payload["items"])


def test_upload_docx_content_can_be_read() -> None:
    docx_bytes = _build_minimal_docx_bytes(
        [
            "早餐位置：二楼自助餐厅。",
            "早餐时间：每天早上7点到10点。",
        ]
    )

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "breakfast.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]
    assert "早餐位置" in upload_response.json()["content_preview"]

    content_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/content",
        headers=auth_headers(),
    )
    assert content_response.status_code == 200
    payload = content_response.json()
    assert "早餐位置：二楼自助餐厅。" in payload["content"]
    assert "早餐时间：每天早上7点到10点。" in payload["content"]


def test_upload_pdf_does_not_show_binary_header() -> None:
    fake_pdf_bytes = (
        b"%PDF-1.7\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog /Pages 2 0 R >>\n"
        b"endobj\n"
        b"stream\n"
        b"\x00\x01\x02\x03binary-payload\n"
        b"endstream\n"
        b"%%EOF"
    )

    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "broken.pdf",
                fake_pdf_bytes,
                "application/pdf",
            )
        },
    )
    assert upload_response.status_code == 201
    preview = upload_response.json()["content_preview"]
    assert "%PDF-" not in preview

    document_id = upload_response.json()["id"]
    content_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/content",
        headers=auth_headers(),
    )
    assert content_response.status_code == 200
    content = content_response.json()["content"]
    assert "%PDF-" not in content


def test_import_qa_pairs_from_excel_with_partial_failures() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(
        [
            "问题",
            "回复答案",
            "回复方式",
            "动作类型",
            "标签",
        ]
    )
    worksheet.append(["早餐几点开始", "早餐每天早上 7 点开始供应。", 0, 1, "早餐,餐饮"])
    worksheet.append(["", "这个问题缺少提问内容", 0, 1, "异常"])
    worksheet.append(["停车场怎么收费", "住店客人免费停车。", "未知类型", 1, "停车"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    import_response = client.post(
        "/api/v1/knowledge/qa-pairs/import",
        headers=auth_headers(),
        files={
            "file": (
                "qa-import.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )

    assert import_response.status_code == 200
    payload = import_response.json()
    assert payload["total_rows"] == 3
    assert payload["success_count"] == 1
    assert payload["failure_count"] == 2
    assert len(payload["errors"]) == 2
    assert payload["imported_items"][0]["source_type"] == "excel_import"

    qa_response = client.get("/api/v1/knowledge/qa-pairs", headers=auth_headers())
    assert qa_response.status_code == 200
    assert any(item["question"] == "早餐几点开始" for item in qa_response.json()["items"])


def test_rag_retrieval_prefers_refreshment_topic_for_coffee_price_query() -> None:
    parking_upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "parking-topic.txt",
                "酒店为住店客人提供免费停车服务，不住店客人超过一小时按每小时收费6元。",
                "text/plain",
            )
        },
    )
    assert parking_upload_response.status_code == 201

    refreshment_upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "refreshment-topic.txt",
                "房间里面提供的水和小吃，都是酒店免费提供的，请尽情享用哦。",
                "text/plain",
            )
        },
    )
    assert refreshment_upload_response.status_code == 201

    retrieved_chunks = knowledge_service.retrieve_document_chunks_for_query(
        "demo-hotel",
        "咖啡免费吗",
        limit=5,
    )

    assert retrieved_chunks
    top_chunk, top_score = retrieved_chunks[0]
    assert top_score >= 0.24
    assert "水和小吃" in top_chunk.content
    assert "停车" not in top_chunk.content


def test_rag_retrieval_prefers_pool_topic_for_pool_existence_query() -> None:
    parking_upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "parking-topic-for-pool-test.txt",
                "酒店为住店客人提供免费停车服务，不住店客人超过一小时按每小时收费6元。",
                "text/plain",
            )
        },
    )
    assert parking_upload_response.status_code == 201

    pool_upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "pool-topic.txt",
                "室内泳池不单独开放，要有沙滩门票才能使用，开放时间为6月到8月底13:00-18:30。",
                "text/plain",
            )
        },
    )
    assert pool_upload_response.status_code == 201

    retrieved_chunks = knowledge_service.retrieve_document_chunks_for_query(
        "demo-hotel",
        "酒店有游泳池吗",
        limit=5,
    )

    assert retrieved_chunks
    top_chunk, top_score = retrieved_chunks[0]
    assert top_score >= 0.24
    assert "泳池" in top_chunk.content
    assert "停车" not in top_chunk.content


def test_rag_retrieval_uses_bailian_semantic_embeddings_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr(knowledge_service.settings, "embedding_provider", "bailian")
    monkeypatch.setattr(knowledge_service.settings, "bailian_api_key", "mock-key")
    monkeypatch.setattr(knowledge_service.settings, "bailian_base_url", "https://mock-bailian.example.com/compatible-mode/v1")
    monkeypatch.setattr(knowledge_service.settings, "bailian_embedding_model", "text-embedding-v4")
    monkeypatch.setattr(knowledge_service.settings, "bailian_embedding_dimension", 768)

    def fake_build_bailian_embeddings(texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            if "abc123" in text or "第一段" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    monkeypatch.setattr(knowledge_service, "_build_bailian_embeddings", fake_build_bailian_embeddings)

    first_upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "semantic-doc-1.txt",
                "这是第一段和目标问题语义相关的说明。",
                "text/plain",
            )
        },
    )
    assert first_upload_response.status_code == 201

    second_upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "semantic-doc-2.txt",
                "这是第二段无关说明。",
                "text/plain",
            )
        },
    )
    assert second_upload_response.status_code == 201

    retrieved_chunks = knowledge_service.retrieve_document_chunks_for_query(
        "demo-hotel",
        "abc123",
        limit=5,
        min_score=0.24,
    )

    assert retrieved_chunks
    top_chunk, top_score = retrieved_chunks[0]
    assert top_score >= 0.24
    assert "第一段" in top_chunk.content


def test_document_chunk_tags_api_supports_view_and_manual_update() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "spa-info.txt",
                "酒店设有SPA养生馆，位于2楼，营业时间10:00-22:00。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    list_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags",
        headers=auth_headers(),
    )
    assert list_response.status_code == 200
    payload = list_response.json()
    assert payload["total"] >= 1
    first_item = payload["items"][0]
    effective_tags = first_item["effective_tags"]
    assert any(tag in effective_tags for tag in ("spa_wellness", "SPA水疗", "SPA", "spa"))

    update_response = client.put(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/{first_item['chunk_id']}",
        headers=auth_headers(),
        json={"tags": ["康体", "放松"]},
    )
    assert update_response.status_code == 200
    updated_payload = update_response.json()
    assert "康体" in updated_payload["manual_tags"]
    assert "放松" in updated_payload["manual_tags"]

    list_after_update = client.get(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags",
        headers=auth_headers(),
    )
    assert list_after_update.status_code == 200
    updated_item = list_after_update.json()["items"][0]
    assert "康体" in updated_item["manual_tags"]
    assert "放松" in updated_item["manual_tags"]


def test_rag_retrieval_supports_spa_alias_query() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "spa-doc.txt",
                "酒店设有SPA养生馆，位于二楼，营业时间10:00-22:00。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    retrieved_chunks = knowledge_service.retrieve_document_chunks_for_query(
        "demo-hotel",
        "酒店有spa吗",
        limit=5,
    )

    assert retrieved_chunks
    top_chunk, top_score = retrieved_chunks[0]
    assert top_score >= 0.24
    assert "SPA" in top_chunk.content or "养生馆" in top_chunk.content


def test_rag_retrieval_can_use_manual_chunk_tags_for_recall() -> None:
    unrelated_upload = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "parking-only.txt",
                "酒店停车场位于地下一层，住店客人可免费停车。",
                "text/plain",
            )
        },
    )
    assert unrelated_upload.status_code == 201

    target_upload = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "family-room.txt",
                "酒店设有家庭活动室，提供桌游和阅读角。",
                "text/plain",
            )
        },
    )
    assert target_upload.status_code == 201
    target_document_id = target_upload.json()["id"]

    chunk_tags_response = client.get(
        f"/api/v1/knowledge/documents/{target_document_id}/chunk-tags",
        headers=auth_headers(),
    )
    assert chunk_tags_response.status_code == 200
    target_chunk_id = chunk_tags_response.json()["items"][0]["chunk_id"]

    update_response = client.put(
        f"/api/v1/knowledge/documents/{target_document_id}/chunk-tags/{target_chunk_id}",
        headers=auth_headers(),
        json={"tags": ["儿童乐园"]},
    )
    assert update_response.status_code == 200

    retrieved_chunks = knowledge_service.retrieve_document_chunks_for_query(
        "demo-hotel",
        "有儿童乐园吗",
        limit=5,
    )
    assert retrieved_chunks
    assert any(score >= 0.24 for _chunk, score in retrieved_chunks)
    assert any(chunk.document_id == target_document_id for chunk, _score in retrieved_chunks)


def test_document_chunk_auto_tags_can_extract_facility_keywords_when_facts_sparse() -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "facility-keywords.txt",
                "咨询有棋牌室 健身房位于客房区域一零一客房服务中心2楼，24小时营业。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    list_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags",
        headers=auth_headers(),
    )
    assert list_response.status_code == 200
    payload = list_response.json()
    assert payload["total"] >= 1
    first_item = payload["items"][0]
    effective_tags = first_item["effective_tags"]
    assert any(tag in effective_tags for tag in ("棋牌室", "棋牌娱乐"))
    assert any(tag in effective_tags for tag in ("健身房", "健身服务"))


def test_document_chunk_llm_label_and_single_tag_delete(monkeypatch) -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "spa-delete-tag.txt",
                "酒店设有SPA养生馆，位于2楼，营业时间10:00-22:00。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    list_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags",
        headers=auth_headers(),
    )
    assert list_response.status_code == 200
    first_item = list_response.json()["items"][0]
    chunk_id = first_item["chunk_id"]
    assert first_item["auto_tags"]

    monkeypatch.setattr(
        knowledge_service,
        "extract_document_chunk_tags_with_llm",
        lambda _content: SimpleNamespace(
            tags=["模型标签A", "模型标签B"],
            provider="deepseek",
            model="deepseek-chat",
            strategy="test_mock",
            error=None,
        ),
    )

    llm_label_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/llm-label",
        headers=auth_headers(),
        json={"overwrite": True},
    )
    assert llm_label_response.status_code == 200
    llm_payload = llm_label_response.json()
    assert llm_payload["total_chunks"] >= 1
    chunk_item = next(item for item in llm_payload["items"] if item["chunk_id"] == chunk_id)
    assert "模型标签A" in chunk_item["llm_tags"]
    assert "模型标签B" in chunk_item["llm_tags"]

    manual_update_response = client.put(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/{chunk_id}",
        headers=auth_headers(),
        json={"tags": ["人工标签A", "人工标签B"]},
    )
    assert manual_update_response.status_code == 200

    auto_tag_to_delete = chunk_item["auto_tags"][0]
    delete_auto_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/{chunk_id}/delete-tag",
        headers=auth_headers(),
        json={"source": "auto", "tag": auto_tag_to_delete},
    )
    assert delete_auto_response.status_code == 200
    assert auto_tag_to_delete not in delete_auto_response.json()["auto_tags"]

    delete_llm_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/{chunk_id}/delete-tag",
        headers=auth_headers(),
        json={"source": "llm", "tag": "模型标签A"},
    )
    assert delete_llm_response.status_code == 200
    assert "模型标签A" not in delete_llm_response.json()["llm_tags"]
    assert "模型标签B" in delete_llm_response.json()["llm_tags"]

    delete_manual_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/{chunk_id}/delete-tag",
        headers=auth_headers(),
        json={"source": "manual", "tag": "人工标签A"},
    )
    assert delete_manual_response.status_code == 200
    assert "人工标签A" not in delete_manual_response.json()["manual_tags"]
    assert "人工标签B" in delete_manual_response.json()["manual_tags"]

    # 手动标签优先进入生效标签（即使自动/模型标签较多）
    update_with_manual_response = client.put(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/{chunk_id}",
        headers=auth_headers(),
        json={"tags": ["下午茶"]},
    )
    assert update_with_manual_response.status_code == 200
    assert "下午茶" in update_with_manual_response.json()["effective_tags"]

    # 生效标签删除：应从三类来源中删除同名标签
    delete_effective_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/{chunk_id}/delete-tag",
        headers=auth_headers(),
        json={"source": "effective", "tag": "下午茶"},
    )
    assert delete_effective_response.status_code == 200
    deleted_payload = delete_effective_response.json()
    assert "下午茶" not in deleted_payload["manual_tags"]
    assert "下午茶" not in deleted_payload["effective_tags"]

    list_after_delete = client.get(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags",
        headers=auth_headers(),
    )
    assert list_after_delete.status_code == 200
    final_item = next(item for item in list_after_delete.json()["items"] if item["chunk_id"] == chunk_id)
    assert auto_tag_to_delete not in final_item["auto_tags"]
    assert "模型标签A" not in final_item["llm_tags"]
    assert "人工标签A" not in final_item["manual_tags"]
    assert "下午茶" not in final_item["effective_tags"]


def test_document_chunk_llm_label_failure_keeps_existing_llm_tags(monkeypatch) -> None:
    upload_response = client.post(
        "/api/v1/knowledge/documents/upload",
        headers=auth_headers(),
        files={
            "file": (
                "llm-tag-failure-keep-existing.txt",
                "酒店提供健身房与SPA服务。",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["id"]

    list_response = client.get(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags",
        headers=auth_headers(),
    )
    assert list_response.status_code == 200
    chunk_id = list_response.json()["items"][0]["chunk_id"]

    # 第一轮：成功写入 LLM 标签
    monkeypatch.setattr(
        knowledge_service,
        "extract_document_chunk_tags_with_llm",
        lambda _content: SimpleNamespace(
            tags=["初始模型标签"],
            provider="deepseek",
            model="deepseek-chat",
            strategy="test_mock_success",
            error=None,
        ),
    )
    first_label_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/llm-label",
        headers=auth_headers(),
        json={"overwrite": True},
    )
    assert first_label_response.status_code == 200
    first_item = next(item for item in first_label_response.json()["items"] if item["chunk_id"] == chunk_id)
    assert "初始模型标签" in first_item["llm_tags"]

    # 第二轮：模型失败，不应覆盖或清空已有标签
    monkeypatch.setattr(
        knowledge_service,
        "extract_document_chunk_tags_with_llm",
        lambda _content: SimpleNamespace(
            tags=[],
            provider="deepseek",
            model="deepseek-chat",
            strategy="test_mock_error",
            error="deepseek_empty_response",
        ),
    )
    second_label_response = client.post(
        f"/api/v1/knowledge/documents/{document_id}/chunk-tags/llm-label",
        headers=auth_headers(),
        json={"overwrite": True},
    )
    assert second_label_response.status_code == 200
    second_payload = second_label_response.json()
    assert second_payload["failed_chunks"] >= 1
    second_item = next(item for item in second_payload["items"] if item["chunk_id"] == chunk_id)
    assert "初始模型标签" in second_item["llm_tags"]


def test_download_collection_form_template() -> None:
    response = client.get("/api/v1/knowledge/collection-form/template", headers=auth_headers())
    assert response.status_code == 200
    disposition = response.headers.get("content-disposition", "")
    assert "attachment;" in disposition
    assert "filename*=UTF-8''" in disposition
    assert len(response.content) > 0


def test_import_collection_form_from_excel_success() -> None:
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "类型（分类）", "回复答案（必填）", "号码"])
    consultation_sheet.append(["咨询退房时间", "入住与离店", "退房时间为中午12点。", ""])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称", "号码", "工单类型id"])
    service_sheet.append(["请求送毛巾", "已为您安排送毛巾。", "", "", "work-order-001"])

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])
    transfer_sheet.append(["转接礼宾部", "现在为您转接礼宾部。", "AI-礼宾部", "80010007"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(),
        files={
            "file": (
                "collection-import.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_rows"] == 3
    assert payload["success_count"] == 3
    assert payload["failure_count"] == 0
    assert payload["consultation_success_count"] == 1
    assert payload["service_success_count"] == 1
    assert payload["transfer_success_count"] == 1
    assert payload["item_catalog_success_count"] == 0


def test_import_collection_form_from_excel_returns_row_errors() -> None:
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "类型（分类）", "回复答案（必填）", "号码"])
    consultation_sheet.append(["咨询停车", "停车", "", ""])
    consultation_sheet.append(["", "停车", "只填答案不应失败", ""])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称", "号码", "工单类型id"])
    service_sheet.append(["请求送毛巾", "", "", "", ""])

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])
    transfer_sheet.append(["转接前台", "现在帮您转接前台。", "AI-前台", "80010003"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(),
        files={
            "file": (
                "collection-import-error.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_rows"] == 3
    assert payload["success_count"] == 2
    assert payload["failure_count"] == 1
    assert payload["consultation_success_count"] == 0
    assert payload["service_success_count"] == 1
    assert payload["transfer_success_count"] == 1
    assert payload["item_catalog_success_count"] == 0
    assert len(payload["errors"]) >= 1
    assert any(item["sheet_name"] == "咨询类问题" for item in payload["errors"])


def test_import_collection_form_item_catalog_sheet_without_validation() -> None:
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "类型（分类）", "回复答案（必填）", "号码"])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称", "号码", "工单类型id"])

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])

    item_sheet = workbook.create_sheet("词典配置")
    item_sheet.append(
        [
            "物品名称（必填）",
            "别称（选填）",
            "引导话术（选填）",
            "可选值（选填）",
            "默认数量（必填）",
            "最大数量（必填）",
            "超量播报话术（选填）",
            "缺货播报话术（选填）",
        ]
    )
    item_sheet.append(["婴儿拖鞋", "", "", "", "", "", "", ""])
    item_sheet.append(["", "", "", "", "", "", "", ""])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    import_response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(),
        files={
            "file": (
                "collection-item-sheet.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert import_response.status_code == 200
    payload = import_response.json()
    assert payload["failure_count"] == 0
    assert payload["item_catalog_success_count"] >= 1

    item_list_response = client.get("/api/v1/service-config/items", headers=auth_headers())
    assert item_list_response.status_code == 200
    assert any(item["item_name"] == "婴儿拖鞋" for item in item_list_response.json()["items"])


def test_import_collection_form_service_intent_allows_empty_answer_for_new_intent() -> None:
    hotel_code = "collection-empty-answer-new-hotel"
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "回复答案（必填）"])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(
        [
            "意图名称（必填）",
            "意图编码（选填）",
            "回复答案（必填）",
            "号码名称",
            "号码",
            "工单类型id",
        ]
    )
    service_sheet.append(["空回复新建服务", "custom_empty_answer_new", "", "", "", ""])

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(hotel_code),
        files={
            "file": (
                "collection-service-empty-answer-new.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["failure_count"] == 0
    assert payload["service_success_count"] == 1

    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers(hotel_code))
    assert intents_response.status_code == 200
    imported = next(
        item for item in intents_response.json()["items"] if item["intent_code"] == "custom_empty_answer_new"
    )
    assert imported["completion_template"] == "好的，已为您安排空回复新建服务，请稍候。"


def test_import_collection_form_service_intent_empty_answer_keeps_existing_completion_template() -> None:
    hotel_code = "collection-empty-answer-existing-hotel"
    create_response = client.post(
        "/api/v1/service-config/intents",
        headers=auth_headers(hotel_code),
        json={
            "intent_code": "custom_empty_answer_existing",
            "intent_name": "空回复已存在服务",
            "description": "测试空回复保留原模板",
            "example_utterances": ["空回复已存在服务"],
            "priority": 100,
            "confirmation_template": "请确认是否需要为您安排空回复已存在服务？",
            "completion_template": "这是历史回复模板，请保留。",
            "more_help_template": "请问还需要其他帮助吗？",
            "cancel_template": "好的，本次需求已取消。",
            "action_type": "broadcast",
            "manual_transfer_round": None,
            "transfer_target_name": None,
            "transfer_target_number": None,
            "work_order_type_id": None,
            "validity_type": "permanent",
            "valid_from": None,
            "valid_to": None,
            "execution_windows": [],
            "is_enabled": True,
        },
    )
    assert create_response.status_code == 201

    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "回复答案（必填）"])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(
        [
            "意图名称（必填）",
            "意图编码（选填）",
            "回复答案（必填）",
            "号码名称",
            "号码",
            "工单类型id",
        ]
    )
    service_sheet.append(["空回复已存在服务", "custom_empty_answer_existing", "", "", "", ""])

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(hotel_code),
        files={
            "file": (
                "collection-service-empty-answer-existing.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["failure_count"] == 0
    assert payload["service_success_count"] == 1

    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers(hotel_code))
    assert intents_response.status_code == 200
    imported = next(
        item for item in intents_response.json()["items"] if item["intent_code"] == "custom_empty_answer_existing"
    )
    assert imported["completion_template"] == "这是历史回复模板，请保留。"


def test_import_collection_form_service_intent_binds_template_slots_when_not_transfer() -> None:
    hotel_code = "collection-slot-bind-hotel"
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "回复答案（必填）"])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(
        [
            "意图名称（必填）",
            "意图编码（选填）",
            "回复答案（必填）",
            "号码名称",
            "号码",
            "工单类型id",
            "必填槽位（一定要收集的信息）",
            "选填槽位（收集但不强制收集的信息）",
        ]
    )
    service_sheet.append(
        [
            "运送物品",
            "deliver_items",
            "好的，已为您安排运送物品。",
            "",
            "",
            "",
            "物品名称,数量",
            "送达时间,放置位置",
        ]
    )

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    import_response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(hotel_code),
        files={
            "file": (
                "collection-slot-bind.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert import_response.status_code == 200
    payload = import_response.json()
    assert payload["failure_count"] == 0
    assert payload["service_success_count"] == 1

    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers(hotel_code))
    assert intents_response.status_code == 200
    imported_intent = next(
        item
        for item in intents_response.json()["items"]
        if item["intent_name"] == "运送物品"
    )

    bindings_response = client.get(
        "/api/v1/service-config/bindings",
        headers=auth_headers(hotel_code),
        params={"service_intent_id": imported_intent["id"]},
    )
    assert bindings_response.status_code == 200
    slot_ids = {item["slot_id"] for item in bindings_response.json()["items"] if item["is_enabled"]}
    assert slot_ids

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers(hotel_code))
    assert slots_response.status_code == 200
    slot_key_by_id = {item["id"]: item["slot_key"] for item in slots_response.json()["items"]}
    bound_slot_keys = {slot_key_by_id[slot_id] for slot_id in slot_ids if slot_id in slot_key_by_id}

    assert {"item_name", "quantity", "delivery_time", "placement_location"} <= bound_slot_keys


def test_import_collection_form_service_intent_without_slots_does_not_bind_slots() -> None:
    hotel_code = "collection-slot-empty-hotel"
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "回复答案（必填）"])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(
        [
            "意图名称（必填）",
            "意图编码（选填）",
            "回复答案（必填）",
            "号码名称",
            "号码",
            "工单类型id",
            "必填槽位（一定要收集的信息）",
            "选填槽位（收集但不强制收集的信息）",
        ]
    )
    service_sheet.append(["运送物品", "deliver_items", "好的，已为您安排运送物品。", "", "", "", "", ""])

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    import_response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(hotel_code),
        files={
            "file": (
                "collection-slot-empty.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert import_response.status_code == 200
    payload = import_response.json()
    assert payload["failure_count"] == 0
    assert payload["service_success_count"] == 1

    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers(hotel_code))
    assert intents_response.status_code == 200
    imported_intent = next(item for item in intents_response.json()["items"] if item["intent_code"] == "deliver_items")

    bindings_response = client.get(
        "/api/v1/service-config/bindings",
        headers=auth_headers(hotel_code),
        params={"service_intent_id": imported_intent["id"]},
    )
    assert bindings_response.status_code == 200
    assert bindings_response.json()["total"] == 0


def test_import_collection_form_service_intent_prefers_explicit_slot_keys() -> None:
    hotel_code = "collection-slot-explicit-hotel"
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])

    consultation_sheet = workbook.create_sheet("咨询类问题")
    consultation_sheet.append(["咨询问题（原始数据）", "回复答案（必填）"])

    service_sheet = workbook.create_sheet("服务类意图")
    service_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称", "号码", "工单类型id", "槽位列表"])
    service_sheet.append(["运送物品", "好的，已为您安排运送物品。", "", "", "", "物品名称,数量"])

    transfer_sheet = workbook.create_sheet("转接类意图")
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称（必填）", "号码（必填）"])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    import_response = client.post(
        "/api/v1/knowledge/collection-form/import",
        headers=auth_headers(hotel_code),
        files={
            "file": (
                "collection-slot-explicit.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert import_response.status_code == 200
    payload = import_response.json()
    assert payload["failure_count"] == 0
    assert payload["service_success_count"] == 1

    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers(hotel_code))
    assert intents_response.status_code == 200
    imported_intent = next(
        item
        for item in intents_response.json()["items"]
        if item["intent_name"] == "运送物品"
    )

    bindings_response = client.get(
        "/api/v1/service-config/bindings",
        headers=auth_headers(hotel_code),
        params={"service_intent_id": imported_intent["id"]},
    )
    assert bindings_response.status_code == 200
    slot_ids = {item["slot_id"] for item in bindings_response.json()["items"] if item["is_enabled"]}
    assert slot_ids

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers(hotel_code))
    assert slots_response.status_code == 200
    slot_key_by_id = {item["id"]: item["slot_key"] for item in slots_response.json()["items"]}
    bound_slot_keys = {slot_key_by_id[slot_id] for slot_id in slot_ids if slot_id in slot_key_by_id}

    assert bound_slot_keys == {"item_name", "quantity"}
