from collections import Counter
from datetime import UTC, datetime
import math
import re
import threading
from typing import Any

from fastapi import HTTPException, status

from app.modules.conversation.service import list_conversation_details
from app.modules.knowledge.service import create_external_draft, list_drafts, list_qa_pairs
from app.modules.service_config.service import get_slot_definition, list_intent_slot_bindings
from app.services.llm_gateway import (
    analyze_business_opportunity_from_turn,
    audit_conversation_turn_quality,
    summarize_uncovered_cluster,
)
from app.storage.state_store import get_state_store, model_dump_jsonable
from app.schemas.conversation import (
    ConversationIntentType,
    ConversationSource,
    ConversationStatus,
    ServiceDialogueState,
)
from app.schemas.knowledge import DraftStatus, KnowledgeStatus
from app.schemas.quality import (
    ClusterConvertToDraftResponse,
    ClusterCoverageStatus,
    QualityFindingCategory,
    QualityFindingRecord,
    QualityFindingSeverity,
    QualityBusinessOpportunityCategorySummaryRead,
    QualityBusinessOpportunityRecord,
    QualityBusinessOpportunitySummaryRead,
    QualityBusinessOpportunityType,
    QualityTaskCreate,
    QualityTaskDetailRead,
    QualityTaskListResponse,
    QualityTaskRead,
    QualityTaskRecord,
    QualityTaskStatus,
    QualityTaskSummary,
    QualityTaskType,
    SessionAuditRowRead,
    UncoveredClusterListResponse,
    UncoveredClusterRead,
    UncoveredClusterRecord,
    build_quality_finding_record,
    build_quality_business_opportunity_record,
    build_quality_task_record,
    build_uncovered_cluster_record,
)

_quality_task_store: dict[str, list[QualityTaskRecord]] = {"demo-hotel": []}
_quality_finding_store: dict[str, list[QualityFindingRecord]] = {}
_session_audit_row_store: dict[str, list[SessionAuditRowRead]] = {}
_business_opportunity_store: dict[str, list[QualityBusinessOpportunityRecord]] = {}
_business_opportunity_summary_store: dict[str, QualityBusinessOpportunitySummaryRead] = {}
_uncovered_cluster_store: dict[str, list[UncoveredClusterRecord]] = {"demo-hotel": []}

_STATE_STORE = get_state_store()
_QUALITY_STATE_NAMESPACE = "quality"
_QUALITY_STATE_LOCK = threading.RLock()

_QUALITY_TASK_STORE_KEY = "quality_task_store"
_QUALITY_FINDING_STORE_KEY = "quality_finding_store"
_QUALITY_SESSION_AUDIT_ROW_STORE_KEY = "session_audit_row_store"
_QUALITY_BUSINESS_OPPORTUNITY_STORE_KEY = "business_opportunity_store"
_QUALITY_BUSINESS_OPPORTUNITY_SUMMARY_STORE_KEY = "business_opportunity_summary_store"
_QUALITY_UNCOVERED_CLUSTER_STORE_KEY = "uncovered_cluster_store"


def _hydrate_quality_state() -> None:
    global _quality_task_store
    global _quality_finding_store
    global _session_audit_row_store
    global _business_opportunity_store
    global _business_opportunity_summary_store
    global _uncovered_cluster_store

    raw_task_store = _STATE_STORE.load_json(
        _QUALITY_STATE_NAMESPACE,
        _QUALITY_TASK_STORE_KEY,
        default=None,
    )
    if isinstance(raw_task_store, dict):
        loaded_task_store: dict[str, list[QualityTaskRecord]] = {}
        for hotel_code, items in raw_task_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[QualityTaskRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(QualityTaskRecord(**item))
                except Exception:
                    continue
            loaded_task_store[hotel_code] = parsed_items
        _quality_task_store = loaded_task_store

    raw_finding_store = _STATE_STORE.load_json(
        _QUALITY_STATE_NAMESPACE,
        _QUALITY_FINDING_STORE_KEY,
        default=None,
    )
    if isinstance(raw_finding_store, dict):
        loaded_finding_store: dict[str, list[QualityFindingRecord]] = {}
        for task_id, items in raw_finding_store.items():
            if not isinstance(task_id, str) or not isinstance(items, list):
                continue
            parsed_items: list[QualityFindingRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(QualityFindingRecord(**item))
                except Exception:
                    continue
            loaded_finding_store[task_id] = parsed_items
        _quality_finding_store = loaded_finding_store

    raw_session_audit_row_store = _STATE_STORE.load_json(
        _QUALITY_STATE_NAMESPACE,
        _QUALITY_SESSION_AUDIT_ROW_STORE_KEY,
        default=None,
    )
    if isinstance(raw_session_audit_row_store, dict):
        loaded_session_audit_row_store: dict[str, list[SessionAuditRowRead]] = {}
        for task_id, items in raw_session_audit_row_store.items():
            if not isinstance(task_id, str) or not isinstance(items, list):
                continue
            parsed_items: list[SessionAuditRowRead] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(SessionAuditRowRead(**item))
                except Exception:
                    continue
            loaded_session_audit_row_store[task_id] = parsed_items
        _session_audit_row_store = loaded_session_audit_row_store

    raw_business_opportunity_store = _STATE_STORE.load_json(
        _QUALITY_STATE_NAMESPACE,
        _QUALITY_BUSINESS_OPPORTUNITY_STORE_KEY,
        default=None,
    )
    if isinstance(raw_business_opportunity_store, dict):
        loaded_business_opportunity_store: dict[str, list[QualityBusinessOpportunityRecord]] = {}
        for task_id, items in raw_business_opportunity_store.items():
            if not isinstance(task_id, str) or not isinstance(items, list):
                continue
            parsed_items: list[QualityBusinessOpportunityRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(QualityBusinessOpportunityRecord(**item))
                except Exception:
                    continue
            loaded_business_opportunity_store[task_id] = parsed_items
        _business_opportunity_store = loaded_business_opportunity_store

    raw_business_opportunity_summary_store = _STATE_STORE.load_json(
        _QUALITY_STATE_NAMESPACE,
        _QUALITY_BUSINESS_OPPORTUNITY_SUMMARY_STORE_KEY,
        default=None,
    )
    if isinstance(raw_business_opportunity_summary_store, dict):
        loaded_business_opportunity_summary_store: dict[str, QualityBusinessOpportunitySummaryRead] = {}
        for task_id, item in raw_business_opportunity_summary_store.items():
            if not isinstance(task_id, str) or not isinstance(item, dict):
                continue
            try:
                loaded_business_opportunity_summary_store[task_id] = QualityBusinessOpportunitySummaryRead(**item)
            except Exception:
                continue
        _business_opportunity_summary_store = loaded_business_opportunity_summary_store

    raw_uncovered_cluster_store = _STATE_STORE.load_json(
        _QUALITY_STATE_NAMESPACE,
        _QUALITY_UNCOVERED_CLUSTER_STORE_KEY,
        default=None,
    )
    if isinstance(raw_uncovered_cluster_store, dict):
        loaded_uncovered_cluster_store: dict[str, list[UncoveredClusterRecord]] = {}
        for hotel_code, items in raw_uncovered_cluster_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[UncoveredClusterRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(UncoveredClusterRecord(**item))
                except Exception:
                    continue
            loaded_uncovered_cluster_store[hotel_code] = parsed_items
        _uncovered_cluster_store = loaded_uncovered_cluster_store


def _persist_quality_state() -> None:
    with _QUALITY_STATE_LOCK:
        _STATE_STORE.save_json(
            _QUALITY_STATE_NAMESPACE,
            _QUALITY_TASK_STORE_KEY,
            model_dump_jsonable(_quality_task_store),
        )
        _STATE_STORE.save_json(
            _QUALITY_STATE_NAMESPACE,
            _QUALITY_FINDING_STORE_KEY,
            model_dump_jsonable(_quality_finding_store),
        )
        _STATE_STORE.save_json(
            _QUALITY_STATE_NAMESPACE,
            _QUALITY_SESSION_AUDIT_ROW_STORE_KEY,
            model_dump_jsonable(_session_audit_row_store),
        )
        _STATE_STORE.save_json(
            _QUALITY_STATE_NAMESPACE,
            _QUALITY_BUSINESS_OPPORTUNITY_STORE_KEY,
            model_dump_jsonable(_business_opportunity_store),
        )
        _STATE_STORE.save_json(
            _QUALITY_STATE_NAMESPACE,
            _QUALITY_BUSINESS_OPPORTUNITY_SUMMARY_STORE_KEY,
            model_dump_jsonable(_business_opportunity_summary_store),
        )
        _STATE_STORE.save_json(
            _QUALITY_STATE_NAMESPACE,
            _QUALITY_UNCOVERED_CLUSTER_STORE_KEY,
            model_dump_jsonable(_uncovered_cluster_store),
        )


_hydrate_quality_state()

CHINESE_STOPWORDS = ("请问", "麻烦", "帮我", "给我", "我想", "我要", "一下", "可以吗", "吗", "吧", "呢", "呀", "啊")
CLUSTER_LABEL_MAPPING = (
    (("房间", "订房", "开房"), "订房/要房需求"),
    (("发票", "专票", "普票"), "开票需求"),
    (("接机", "送机", "机场"), "接送机需求"),
    (("早餐", "早饭"), "早餐咨询"),
    (("停车", "车位"), "停车咨询"),
    (("洗衣", "洗衣服"), "洗衣服务"),
    (("行李", "拿行李", "送行李"), "行李服务"),
)

BUSINESS_OPPORTUNITY_TYPE_LABELS: dict[QualityBusinessOpportunityType, str] = {
    QualityBusinessOpportunityType.ROOM_BOOKING: "订房需求",
    QualityBusinessOpportunityType.CATERING_ORDER: "订餐送餐需求",
    QualityBusinessOpportunityType.ROOM_UPGRADE: "升级加购机会",
    QualityBusinessOpportunityType.STAY_EXTENSION: "续住延退机会",
    QualityBusinessOpportunityType.TRANSPORT_SERVICE: "接送与叫车需求",
    QualityBusinessOpportunityType.LAUNDRY_SERVICE: "洗衣烘干需求",
    QualityBusinessOpportunityType.COMPLAINT_RECOVERY: "投诉补救机会",
    QualityBusinessOpportunityType.MANUAL_FOLLOWUP: "人工跟进机会",
    QualityBusinessOpportunityType.OTHER: "其他商机",
}


def _normalize_text(value: str) -> str:
    return re.sub(r"[\s，。！？；：、,.!?;:（）()\"'“”]+", "", value).casefold()


def _build_ngrams(value: str, size: int = 2) -> set[str]:
    normalized = _normalize_text(value)

    if not normalized:
        return set()

    if len(normalized) <= size:
        return {normalized}

    return {normalized[index : index + size] for index in range(len(normalized) - size + 1)}


def _score_text_match(query: str, candidate: str) -> float:
    normalized_query = _normalize_text(query)
    normalized_candidate = _normalize_text(candidate)

    if not normalized_query or not normalized_candidate:
        return 0.0

    if normalized_query == normalized_candidate:
        return 1.0

    if normalized_query in normalized_candidate or normalized_candidate in normalized_query:
        return 0.92

    query_ngrams = _build_ngrams(normalized_query)
    candidate_ngrams = _build_ngrams(normalized_candidate)

    if not query_ngrams or not candidate_ngrams:
        return 0.0

    return len(query_ngrams & candidate_ngrams) / len(query_ngrams | candidate_ngrams)


def _text_vector(value: str, *, size: int = 2) -> dict[str, float]:
    vector: dict[str, float] = {}
    for token in _build_ngrams(value, size=size):
        vector[token] = vector.get(token, 0.0) + 1.0
    return vector


def _cosine_similarity(vector_a: dict[str, float], vector_b: dict[str, float]) -> float:
    if not vector_a or not vector_b:
        return 0.0

    dot_product = sum(weight * vector_b.get(token, 0.0) for token, weight in vector_a.items())
    if dot_product <= 0:
        return 0.0

    norm_a = math.sqrt(sum(weight * weight for weight in vector_a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in vector_b.values()))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def _ensure_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None

    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)

    return value.astimezone(UTC)


def _dedupe_preserve_order(values: list[str], *, limit: int | None = None) -> list[str]:
    unique_values: list[str] = []
    seen: set[str] = set()

    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        unique_values.append(normalized)
        seen.add(normalized)
        if limit is not None and len(unique_values) >= limit:
            break

    return unique_values


def _session_in_task_scope(
    session_created_at: datetime,
    *,
    started_from: datetime | None,
    started_to: datetime | None,
) -> bool:
    created_at_utc = _ensure_utc(session_created_at)
    if created_at_utc is None:
        return False

    if started_from is not None and created_at_utc < started_from:
        return False

    if started_to is not None and created_at_utc > started_to:
        return False

    return True


def _filter_sessions_by_task_scope(task: QualityTaskRecord, sessions: list[Any]) -> list[Any]:
    if task.session_started_from is None and task.session_started_to is None:
        return sessions

    started_from = _ensure_utc(task.session_started_from)
    started_to = _ensure_utc(task.session_started_to)
    return [
        session
        for session in sessions
        if _session_in_task_scope(
            session.created_at,
            started_from=started_from,
            started_to=started_to,
        )
    ]


def _published_qa_phrases(hotel_code: str) -> list[str]:
    phrases: list[str] = []
    for item in list_qa_pairs(hotel_code).items:
        if item.status != KnowledgeStatus.PUBLISHED:
            continue
        phrases.append(item.question)
        phrases.extend(item.similar_questions)
    return [phrase.strip() for phrase in phrases if phrase.strip()]


def _best_similarity_with_published_qa(user_message: str, published_phrases: list[str]) -> float:
    if not published_phrases:
        return 0.0
    return max((_score_text_match(user_message, phrase) for phrase in published_phrases), default=0.0)


def _infer_session_audit_root_cause(
    *,
    matched_intent_type: ConversationIntentType,
    intent_is_correct: bool,
    slot_is_correct: bool | None,
    source: ConversationSource,
    vector_retrieval_is_correct: bool | None,
    should_have_retrieval: bool,
    knowledge_gap: bool,
    answer_accuracy_score: int,
) -> tuple[str, str]:
    if not intent_is_correct:
        return "intent_recognition_error", "意图识别错误或边界判定不准，导致后续处理链路偏离。"

    if matched_intent_type == ConversationIntentType.SERVICE and slot_is_correct is False:
        return "slot_extraction_error", "服务槽位提取不完整或提取错误，影响服务信息收集与执行。"

    if source == ConversationSource.FALLBACK and should_have_retrieval:
        return "vector_retrieval_failed", "问题与已有知识相近，但未召回有效知识，属于检索召回失败。"

    if vector_retrieval_is_correct is False:
        return "vector_retrieval_failed", "已进入检索链路但召回结果不相关或不足，导致回答不可靠。"

    if knowledge_gap:
        return "knowledge_not_covered", "知识库未覆盖该问题或覆盖不完整，需要补充标准知识。"

    if answer_accuracy_score < 70:
        return "answer_generation_error", "命中链路存在但答案生成或组织表达与知识口径不一致。"

    return "ok", "本轮质检通过，未发现明显错误。"


def _default_task_name(task_type: QualityTaskType) -> str:
    label_mapping = {
        QualityTaskType.KNOWLEDGE_AUDIT: "知识质检任务",
        QualityTaskType.SESSION_AUDIT: "会话质检任务",
        QualityTaskType.UNCOVERED_CLUSTER: "未覆盖问题聚类任务",
    }
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"{label_mapping[task_type]} {timestamp}"


def _replace_task(hotel_code: str, task: QualityTaskRecord) -> None:
    tasks = _quality_task_store.setdefault(hotel_code, [])

    for index, item in enumerate(tasks):
        if item.id == task.id:
            tasks[index] = task
            _persist_quality_state()
            return

    tasks.append(task)
    _persist_quality_state()


def _get_task(hotel_code: str, task_id: str) -> QualityTaskRecord:
    for item in _quality_task_store.get(hotel_code, []):
        if item.id == task_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Quality task not found.")


def _replace_cluster(hotel_code: str, cluster: UncoveredClusterRecord) -> None:
    items = _uncovered_cluster_store.setdefault(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == cluster.id:
            items[index] = cluster
            _persist_quality_state()
            return

    items.append(cluster)
    _persist_quality_state()


def _get_cluster(hotel_code: str, cluster_id: str) -> UncoveredClusterRecord:
    for item in _uncovered_cluster_store.get(hotel_code, []):
        if item.id == cluster_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uncovered cluster not found.")


def _build_summary(findings: list[QualityFindingRecord], metrics: dict[str, Any]) -> QualityTaskSummary:
    severity_counter = Counter(item.severity for item in findings)
    return QualityTaskSummary(
        total_findings=len(findings),
        high_severity_count=severity_counter.get(QualityFindingSeverity.HIGH, 0),
        medium_severity_count=severity_counter.get(QualityFindingSeverity.MEDIUM, 0),
        low_severity_count=severity_counter.get(QualityFindingSeverity.LOW, 0),
        metrics=metrics,
    )


def _audit_knowledge(task: QualityTaskRecord) -> tuple[list[QualityFindingRecord], dict[str, Any]]:
    qa_items = list_qa_pairs(task.hotel_code).items
    draft_items = list_drafts(task.hotel_code).items
    findings: list[QualityFindingRecord] = []

    duplicate_question_map: dict[str, list[Any]] = {}
    for qa_item in qa_items:
        duplicate_question_map.setdefault(_normalize_text(qa_item.question), []).append(qa_item)

    for group in duplicate_question_map.values():
        if len(group) < 2:
            continue

        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.DUPLICATE_QUESTION,
                severity=QualityFindingSeverity.HIGH,
                subject_type="qa_pair",
                subject_id=group[0].id,
                subject_name=group[0].question,
                title=f"发现重复问题：{group[0].question}",
                detail=f"共有 {len(group)} 条知识使用了相同问题表达，可能导致维护口径冲突。",
                suggestion="建议合并重复问答，对标准答案保留单一权威版本。",
                evidence=[item.id for item in group],
            )
        )

    for qa_item in qa_items:
        if qa_item.status == KnowledgeStatus.INACTIVE:
            findings.append(
                build_quality_finding_record(
                    task_id=task.id,
                    category=QualityFindingCategory.INACTIVE_KNOWLEDGE,
                    severity=QualityFindingSeverity.MEDIUM,
                    subject_type="qa_pair",
                    subject_id=qa_item.id,
                    subject_name=qa_item.question,
                    title=f"知识已失效：{qa_item.question}",
                    detail="该知识处于失效状态，运行时不会命中，但仍需要确认是否应该恢复或删除。",
                    suggestion="建议确认是否已被新知识替代；若仍有效，请重新发布。",
                )
            )

        if len(_normalize_text(qa_item.standard_answer)) < 12:
            findings.append(
                build_quality_finding_record(
                    task_id=task.id,
                    category=QualityFindingCategory.SHORT_ANSWER,
                    severity=QualityFindingSeverity.LOW,
                    subject_type="qa_pair",
                    subject_id=qa_item.id,
                    subject_name=qa_item.question,
                    title=f"标准答案偏短：{qa_item.question}",
                    detail="标准答案内容过短，后续即使做基于标准答案的改写，也容易缺少完整服务口径。",
                    suggestion="建议补充适用条件、位置、时间或注意事项，确保大模型只能在完整标准答案上改写。",
                    evidence=[qa_item.standard_answer],
                )
            )

        valid_to = _ensure_utc(qa_item.valid_to)
        if qa_item.validity_type == "fixed_time" and valid_to is not None and valid_to < datetime.now(UTC):
            findings.append(
                build_quality_finding_record(
                    task_id=task.id,
                    category=QualityFindingCategory.EXPIRED_KNOWLEDGE,
                    severity=QualityFindingSeverity.HIGH,
                    subject_type="qa_pair",
                    subject_id=qa_item.id,
                    subject_name=qa_item.question,
                    title=f"知识已过期：{qa_item.question}",
                    detail=f"该知识有效期已结束：{valid_to.isoformat()}。",
                    suggestion="建议尽快失效或更新该知识，避免仍被运营人员误用。",
                )
            )

    for draft_item in draft_items:
        if draft_item.status != DraftStatus.PENDING_REVIEW:
            continue

        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.PENDING_DRAFT,
                severity=QualityFindingSeverity.MEDIUM,
                subject_type="draft",
                subject_id=draft_item.id,
                subject_name=draft_item.question,
                title=f"存在待审核草稿：{draft_item.question}",
                detail=f"来源文档：{draft_item.source_document_name}，尚未转正为正式知识。",
                suggestion="建议知识运营尽快审核草稿，减少运行时命中文档草稿而非正式知识的情况。",
            )
        )

    metrics = {
        "qa_total": len(qa_items),
        "published_qa_count": len([item for item in qa_items if item.status == KnowledgeStatus.PUBLISHED]),
        "inactive_qa_count": len([item for item in qa_items if item.status == KnowledgeStatus.INACTIVE]),
        "pending_draft_count": len([item for item in draft_items if item.status == DraftStatus.PENDING_REVIEW]),
    }
    return findings, metrics


def _required_slot_keys(hotel_code: str, service_intent_id: str | None) -> list[str]:
    if not service_intent_id:
        return []

    required_slots: list[str] = []
    bindings = list_intent_slot_bindings(hotel_code, service_intent_id=service_intent_id).items
    for binding in bindings:
        if not binding.is_enabled or not binding.is_required:
            continue

        slot = get_slot_definition(hotel_code, binding.slot_id)
        if not slot.is_enabled:
            continue

        required_slots.append(slot.slot_key)

    return required_slots


def _severity_by_score(score: int) -> QualityFindingSeverity:
    if score < 45:
        return QualityFindingSeverity.HIGH
    if score < 70:
        return QualityFindingSeverity.MEDIUM
    return QualityFindingSeverity.LOW


def _append_llm_quality_findings(
    findings: list[QualityFindingRecord],
    *,
    task: QualityTaskRecord,
    session_id: str,
    turn_id: str,
    matched_intent: str,
    user_message: str,
    assistant_message: str,
    answer_accuracy_score: int,
    answer_accuracy_reason: str,
    intent_recognition_score: int,
    intent_recognition_reason: str,
    slot_extraction_score: int,
    slot_extraction_reason: str,
    humanization_score: int,
    humanization_reason: str,
    knowledge_gap: bool,
    knowledge_gap_reason: str | None,
    suggested_uncovered_question: str | None,
    is_service_turn: bool,
) -> None:
    evidence = [user_message, assistant_message]

    if answer_accuracy_score < 70:
        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.ANSWER_ACCURACY_RISK,
                severity=_severity_by_score(answer_accuracy_score),
                subject_type="conversation_turn",
                subject_id=turn_id,
                subject_name=matched_intent,
                title=f"回复准确性不足：{session_id}",
                detail=f"准确性评分 {answer_accuracy_score}/100：{answer_accuracy_reason}",
                suggestion="建议核对命中知识与回复生成逻辑，补齐关键信息后再发布口径。",
                evidence=evidence,
            )
        )

    if intent_recognition_score < 70:
        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.INTENT_RECOGNITION_RISK,
                severity=_severity_by_score(intent_recognition_score),
                subject_type="conversation_turn",
                subject_id=turn_id,
                subject_name=matched_intent,
                title=f"意图识别风险：{session_id}",
                detail=f"意图评分 {intent_recognition_score}/100：{intent_recognition_reason}",
                suggestion="建议补充意图样例、优化阈值，并增加与相近意图的区分短语。",
                evidence=evidence,
            )
        )

    if is_service_turn and slot_extraction_score < 70:
        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.SLOT_EXTRACTION_RISK,
                severity=_severity_by_score(slot_extraction_score),
                subject_type="conversation_turn",
                subject_id=turn_id,
                subject_name=matched_intent,
                title=f"槽位提取风险：{session_id}",
                detail=f"槽位评分 {slot_extraction_score}/100：{slot_extraction_reason}",
                suggestion="建议检查槽位模板和追问顺序，必要时增加显式确认问题。",
                evidence=evidence,
            )
        )

    if humanization_score < 70:
        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.HUMANIZATION_RISK,
                severity=QualityFindingSeverity.MEDIUM if humanization_score < 45 else QualityFindingSeverity.LOW,
                subject_type="conversation_turn",
                subject_id=turn_id,
                subject_name=matched_intent,
                title=f"回复人性化不足：{session_id}",
                detail=f"人性化评分 {humanization_score}/100：{humanization_reason}",
                suggestion="建议增加礼貌表达、步骤指引和可执行说明，减少机械回复。",
                evidence=evidence,
            )
        )

    if knowledge_gap:
        gap_reason = knowledge_gap_reason or "该问题当前知识覆盖不足。"
        gap_evidence = [suggested_uncovered_question] if suggested_uncovered_question else [user_message]
        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.KNOWLEDGE_GAP,
                severity=QualityFindingSeverity.HIGH,
                subject_type="conversation_turn",
                subject_id=turn_id,
                subject_name=matched_intent,
                title=f"发现知识覆盖缺口：{session_id}",
                detail=gap_reason,
                suggestion="建议将该问题纳入未覆盖聚类，补充标准问答并完成审核发布。",
                evidence=gap_evidence,
            )
        )


def _extract_turn_id_from_session_audit_row_id(value: str) -> str | None:
    parts = [item.strip() for item in value.split(":") if item.strip()]
    if not parts:
        return None
    candidate = parts[-1]
    return candidate if re.fullmatch(r"[0-9a-fA-F-]{32,36}", candidate) else None


def _normalize_opportunity_type(value: str | None) -> QualityBusinessOpportunityType:
    if not value:
        return QualityBusinessOpportunityType.OTHER
    normalized = value.strip().lower()
    for item in QualityBusinessOpportunityType:
        if item.value == normalized:
            return item
    return QualityBusinessOpportunityType.OTHER


def _build_business_opportunity_summary(
    opportunities: list[QualityBusinessOpportunityRecord],
) -> QualityBusinessOpportunitySummaryRead:
    if not opportunities:
        return QualityBusinessOpportunitySummaryRead()

    category_counter: Counter[QualityBusinessOpportunityType] = Counter()
    category_session_ids: dict[QualityBusinessOpportunityType, list[str]] = {}

    for item in opportunities:
        category_counter[item.opportunity_type] += 1
        existing_session_ids = category_session_ids.setdefault(item.opportunity_type, [])
        if item.session_id not in existing_session_ids:
            existing_session_ids.append(item.session_id)

    category_breakdown = [
        QualityBusinessOpportunityCategorySummaryRead(
            opportunity_type=opportunity_type,
            opportunity_name=BUSINESS_OPPORTUNITY_TYPE_LABELS.get(opportunity_type, opportunity_type.value),
            count=count,
            session_ids=category_session_ids.get(opportunity_type, []),
        )
        for opportunity_type, count in category_counter.most_common()
    ]

    summary_text = (
        f"为酒店发现 {len(opportunities)} 条商机，涉及 {len(category_breakdown)} 个分类："
        + "、".join(f"{item.opportunity_name}{item.count}条" for item in category_breakdown)
        + "。"
    )

    return QualityBusinessOpportunitySummaryRead(
        total_count=len(opportunities),
        category_count=len(category_breakdown),
        category_breakdown=category_breakdown,
        summary_text=summary_text,
    )


def _build_session_business_opportunities(
    *,
    task: QualityTaskRecord,
    session_audit_rows: list[SessionAuditRowRead],
) -> tuple[list[QualityBusinessOpportunityRecord], QualityBusinessOpportunitySummaryRead]:
    opportunity_by_type_and_session: dict[tuple[QualityBusinessOpportunityType, str], QualityBusinessOpportunityRecord] = {}

    for row in session_audit_rows:
        insight = analyze_business_opportunity_from_turn(
            user_message=row.question,
            assistant_message=row.assistant_reply,
            recognized_intent=row.recognized_intent,
            root_cause_code=row.root_cause_code,
            root_cause_analysis=row.root_cause_analysis,
        )
        if not insight.is_opportunity:
            continue

        normalized_type = _normalize_opportunity_type(insight.opportunity_type)
        confidence = max(0.0, min(1.0, insight.confidence))
        if confidence < 0.55:
            continue

        opportunity_name = (
            (insight.opportunity_name or "").strip()
            or BUSINESS_OPPORTUNITY_TYPE_LABELS.get(normalized_type, normalized_type.value)
        )

        record = build_quality_business_opportunity_record(
            task_id=task.id,
            session_id=row.session_id,
            turn_id=_extract_turn_id_from_session_audit_row_id(row.id),
            opportunity_type=normalized_type,
            opportunity_name=opportunity_name,
            confidence=confidence,
            reason=(insight.reason or "模型未提供原因。").strip(),
            suggested_action=(
                (insight.suggested_action or "").strip() or "建议人工跟进该线索并记录转化结果。"
            ),
            source_turn_question=row.question,
            source_turn_reply=row.assistant_reply,
            llm_provider=insight.provider,
            llm_model=insight.model,
            llm_strategy=insight.strategy,
            llm_error=insight.error,
        )

        dedupe_key = (normalized_type, row.session_id)
        existed = opportunity_by_type_and_session.get(dedupe_key)
        if existed is None or record.confidence > existed.confidence:
            opportunity_by_type_and_session[dedupe_key] = record

    opportunities = sorted(
        opportunity_by_type_and_session.values(),
        key=lambda item: (item.confidence, item.session_id),
        reverse=True,
    )
    summary = _build_business_opportunity_summary(opportunities)
    return opportunities, summary


def _audit_sessions(
    task: QualityTaskRecord,
) -> tuple[
    list[QualityFindingRecord],
    dict[str, Any],
    list[SessionAuditRowRead],
    list[QualityBusinessOpportunityRecord],
    QualityBusinessOpportunitySummaryRead,
]:
    sessions = _filter_sessions_by_task_scope(task, list_conversation_details(task.hotel_code))
    qa_items = list_qa_pairs(task.hotel_code).items
    qa_answer_map = {item.id: item.standard_answer for item in qa_items}
    draft_answer_map = {item.id: item.standard_answer for item in list_drafts(task.hotel_code).items}
    published_qa_phrases = _published_qa_phrases(task.hotel_code)
    required_slot_cache: dict[str, list[str]] = {}
    findings: list[QualityFindingRecord] = []
    session_audit_rows: list[SessionAuditRowRead] = []
    fallback_session_count = 0
    clarification_session_count = 0
    unresolved_service_count = 0
    audited_turn_count = 0
    service_turn_count = 0
    answer_score_total = 0
    intent_score_total = 0
    slot_score_total = 0
    humanization_score_total = 0
    knowledge_gap_turn_count = 0
    llm_audit_error_count = 0
    llm_strategy_counter: Counter[str] = Counter()
    root_cause_counter: Counter[str] = Counter()

    for session in sessions:
        fallback_turns = [turn for turn in session.turns if turn.source == ConversationSource.FALLBACK]
        clarification_turns = [turn for turn in session.turns if turn.clarification_reason]
        document_draft_hits = [turn for turn in session.turns if turn.source == ConversationSource.DOCUMENT_DRAFT]

        if fallback_turns:
            fallback_session_count += 1
            findings.append(
                build_quality_finding_record(
                    task_id=task.id,
                    category=QualityFindingCategory.FALLBACK_SESSION,
                    severity=QualityFindingSeverity.HIGH,
                    subject_type="conversation_session",
                    subject_id=session.id,
                    subject_name=session.current_intent,
                    title=f"会话出现未命中兜底：{session.id}",
                    detail=f"该会话共有 {len(fallback_turns)} 次消息未命中咨询知识或服务配置。",
                    suggestion="建议将这些问题纳入未覆盖聚类，并评估是否补充标准问答或新服务意图。",
                    evidence=[turn.user_message for turn in fallback_turns[:5]],
                )
            )

        if len(clarification_turns) >= 2:
            clarification_session_count += 1
            findings.append(
                build_quality_finding_record(
                    task_id=task.id,
                    category=QualityFindingCategory.CLARIFICATION_OVERUSE,
                    severity=QualityFindingSeverity.MEDIUM,
                    subject_type="conversation_session",
                    subject_id=session.id,
                    subject_name=session.current_service_intent_name or session.current_intent,
                    title=f"澄清轮次偏多：{session.id}",
                    detail=f"该会话触发了 {len(clarification_turns)} 次澄清，用户体验可能变差。",
                    suggestion="建议优化槽位提取规则、减少模糊追问，并补充更明确的确认话术。",
                    evidence=[turn.user_message for turn in clarification_turns[:5]],
                )
            )

        if document_draft_hits:
            findings.append(
                build_quality_finding_record(
                    task_id=task.id,
                    category=QualityFindingCategory.DOCUMENT_DRAFT_HIT,
                    severity=QualityFindingSeverity.LOW,
                    subject_type="conversation_session",
                    subject_id=session.id,
                    subject_name=session.current_intent,
                    title=f"会话命中文档草稿：{session.id}",
                    detail="当前回答来自文档解析草稿，而非正式发布知识。",
                    suggestion="建议审核并发布对应草稿，避免运行时依赖临时知识。",
                    evidence=[turn.user_message for turn in document_draft_hits[:5]],
                )
            )

        if (
            session.current_intent_type == ConversationIntentType.SERVICE
            and session.status != ConversationStatus.COMPLETED
            and session.dialogue_state
            in {
                ServiceDialogueState.SLOT_FILLING,
                ServiceDialogueState.CLARIFYING,
                ServiceDialogueState.CONFIRMING,
                ServiceDialogueState.FALLBACK,
            }
        ):
            unresolved_service_count += 1
            findings.append(
                build_quality_finding_record(
                    task_id=task.id,
                    category=QualityFindingCategory.UNRESOLVED_SERVICE,
                    severity=QualityFindingSeverity.MEDIUM,
                    subject_type="conversation_session",
                    subject_id=session.id,
                    subject_name=session.current_service_intent_name,
                    title=f"服务会话未闭环：{session.id}",
                    detail=f"当前服务状态为 {session.dialogue_state.value}，会话尚未完成。",
                    suggestion="建议检查该服务意图的必填槽位、追问顺序和确认策略，降低中途挂起比例。",
                    evidence=[session.last_user_message or "", session.last_assistant_message or ""],
                )
            )

        for turn in session.turns:
            user_message = turn.user_message.strip()
            assistant_message = turn.assistant_message.strip()
            if not user_message or not assistant_message:
                continue

            expected_answer = None
            if turn.source == ConversationSource.QA_PAIR and turn.knowledge_id:
                expected_answer = qa_answer_map.get(turn.knowledge_id)
            elif turn.source == ConversationSource.DOCUMENT_DRAFT and turn.knowledge_id:
                expected_answer = draft_answer_map.get(turn.knowledge_id)

            expected_slots: list[str] = []
            if turn.matched_intent_type == ConversationIntentType.SERVICE:
                service_intent_id = turn.knowledge_id or session.current_service_intent_id
                if service_intent_id:
                    if service_intent_id not in required_slot_cache:
                        required_slot_cache[service_intent_id] = _required_slot_keys(task.hotel_code, service_intent_id)
                    expected_slots = required_slot_cache.get(service_intent_id, [])

            llm_quality = audit_conversation_turn_quality(
                user_message=user_message,
                assistant_message=assistant_message,
                matched_intent=turn.matched_intent,
                matched_intent_type=turn.matched_intent_type.value,
                source=turn.source.value,
                expected_answer=expected_answer,
                expected_slots=expected_slots,
                slot_values=turn.slot_values,
                missing_slots=turn.missing_slots,
                service_state=turn.service_state.value if turn.service_state else None,
            )

            audited_turn_count += 1
            answer_score_total += llm_quality.answer_accuracy_score
            intent_score_total += llm_quality.intent_recognition_score
            humanization_score_total += llm_quality.humanization_score
            llm_strategy_counter[llm_quality.strategy] += 1

            is_service_turn = turn.matched_intent_type == ConversationIntentType.SERVICE
            if is_service_turn:
                service_turn_count += 1
                slot_score_total += llm_quality.slot_extraction_score

            if llm_quality.knowledge_gap:
                knowledge_gap_turn_count += 1
            if llm_quality.error:
                llm_audit_error_count += 1

            _append_llm_quality_findings(
                findings,
                task=task,
                session_id=session.id,
                turn_id=turn.id,
                matched_intent=turn.matched_intent,
                user_message=user_message,
                assistant_message=assistant_message,
                answer_accuracy_score=llm_quality.answer_accuracy_score,
                answer_accuracy_reason=llm_quality.answer_accuracy_reason,
                intent_recognition_score=llm_quality.intent_recognition_score,
                intent_recognition_reason=llm_quality.intent_recognition_reason,
                slot_extraction_score=llm_quality.slot_extraction_score,
                slot_extraction_reason=llm_quality.slot_extraction_reason,
                humanization_score=llm_quality.humanization_score,
                humanization_reason=llm_quality.humanization_reason,
                knowledge_gap=llm_quality.knowledge_gap,
                knowledge_gap_reason=llm_quality.knowledge_gap_reason,
                suggested_uncovered_question=llm_quality.suggested_uncovered_question,
                is_service_turn=is_service_turn,
            )

            intent_is_correct = llm_quality.intent_recognition_score >= 70
            slot_is_correct = llm_quality.slot_extraction_score >= 70 if is_service_turn else None
            extracted_slots = turn.slot_values or {}

            should_have_retrieval = (
                turn.matched_intent_type == ConversationIntentType.CONSULTATION
                and _best_similarity_with_published_qa(user_message, published_qa_phrases) >= 0.28
            )
            vector_retrieval_knowledge: list[str] = []
            if turn.source == ConversationSource.RAG:
                if turn.knowledge_name:
                    vector_retrieval_knowledge.append(turn.knowledge_name)
                elif turn.knowledge_id:
                    vector_retrieval_knowledge.append(turn.knowledge_id)

            vector_retrieval_is_correct: bool | None = None
            if turn.matched_intent_type == ConversationIntentType.CONSULTATION:
                if turn.source in {ConversationSource.QA_PAIR, ConversationSource.DOCUMENT_DRAFT}:
                    vector_retrieval_is_correct = True
                elif turn.source == ConversationSource.RAG:
                    vector_retrieval_is_correct = (
                        llm_quality.answer_accuracy_score >= 70 and not llm_quality.knowledge_gap
                    )
                elif turn.source == ConversationSource.FALLBACK and should_have_retrieval:
                    vector_retrieval_is_correct = False

            root_cause_code, root_cause_analysis = _infer_session_audit_root_cause(
                matched_intent_type=turn.matched_intent_type,
                intent_is_correct=intent_is_correct,
                slot_is_correct=slot_is_correct,
                source=turn.source,
                vector_retrieval_is_correct=vector_retrieval_is_correct,
                should_have_retrieval=should_have_retrieval,
                knowledge_gap=llm_quality.knowledge_gap,
                answer_accuracy_score=llm_quality.answer_accuracy_score,
            )
            root_cause_counter[root_cause_code] += 1

            session_audit_rows.append(
                SessionAuditRowRead(
                    id=f"{task.id}:{turn.id}",
                    task_id=task.id,
                    session_id=session.id,
                    question=user_message,
                    assistant_reply=assistant_message,
                    recognized_intent=turn.matched_intent,
                    intent_is_correct=intent_is_correct,
                    extracted_slots=extracted_slots,
                    slot_is_correct=slot_is_correct,
                    vector_retrieval_knowledge=vector_retrieval_knowledge,
                    vector_retrieval_is_correct=vector_retrieval_is_correct,
                    root_cause_code=root_cause_code,
                    root_cause_analysis=root_cause_analysis,
                )
            )

    opportunities, opportunity_summary = _build_session_business_opportunities(
        task=task,
        session_audit_rows=session_audit_rows,
    )

    metrics = {
        "session_total": len(sessions),
        "fallback_session_count": fallback_session_count,
        "clarification_session_count": clarification_session_count,
        "unresolved_service_count": unresolved_service_count,
        "audited_turn_count": audited_turn_count,
        "service_turn_count": service_turn_count,
        "session_audit_row_count": len(session_audit_rows),
        "vector_retrieval_failed_count": root_cause_counter.get("vector_retrieval_failed", 0),
        "knowledge_not_covered_count": root_cause_counter.get("knowledge_not_covered", 0),
        "intent_error_count": root_cause_counter.get("intent_recognition_error", 0),
        "slot_error_count": root_cause_counter.get("slot_extraction_error", 0),
        "avg_answer_accuracy_score": round(answer_score_total / audited_turn_count, 2) if audited_turn_count else 0,
        "avg_intent_recognition_score": round(intent_score_total / audited_turn_count, 2) if audited_turn_count else 0,
        "avg_slot_extraction_score": round(slot_score_total / service_turn_count, 2) if service_turn_count else 0,
        "avg_humanization_score": round(humanization_score_total / audited_turn_count, 2) if audited_turn_count else 0,
        "knowledge_gap_turn_count": knowledge_gap_turn_count,
        "llm_audit_error_count": llm_audit_error_count,
        "llm_quality_strategy": llm_strategy_counter.most_common(1)[0][0] if llm_strategy_counter else "none",
        "business_opportunity_count": len(opportunities),
        "business_opportunity_category_count": opportunity_summary.category_count,
    }
    return findings, metrics, session_audit_rows, opportunities, opportunity_summary


def _clean_question_text(value: str) -> str:
    cleaned = value.strip()
    for token in CHINESE_STOPWORDS:
        cleaned = cleaned.replace(token, "")

    cleaned = re.sub(r"[，。！？,.!?]+$", "", cleaned).strip()
    return cleaned or value.strip()


def _infer_cluster_type(sample_questions: list[str]) -> str:
    joined_text = " ".join(sample_questions)

    for keywords, label in CLUSTER_LABEL_MAPPING:
        if any(keyword in joined_text for keyword in keywords):
            return label

    cleaned_questions = [_clean_question_text(item) for item in sample_questions if item.strip()]
    if not cleaned_questions:
        return "未识别问题"

    representative = min(cleaned_questions, key=len)
    return representative[:24]


def _suggest_cluster_question(cluster_type: str, sample_questions: list[str]) -> str:
    mapping = {
        "订房/要房需求": "我想预订房间，该怎么操作？",
        "开票需求": "酒店可以开发票吗？怎么开？",
        "接送机需求": "酒店有接送机服务吗？",
        "早餐咨询": "酒店早餐几点开始，在哪里用餐？",
        "停车咨询": "酒店停车怎么收费？住店有优惠吗？",
        "洗衣服务": "酒店有洗衣服务吗？怎么收费和取送？",
        "行李服务": "酒店可以帮忙寄存或送取行李吗？",
    }
    if cluster_type in mapping:
        return mapping[cluster_type]

    cleaned_questions = [_clean_question_text(item) for item in sample_questions if item.strip()]
    if cleaned_questions:
        candidate = cleaned_questions[0]
        if not candidate.endswith(("？", "?")):
            candidate = f"{candidate}？"
        return candidate[:80]

    return f"请问{cluster_type}怎么办？"


def _suggest_cluster_answer(cluster_type: str) -> str:
    template_map = {
        "订房/要房需求": "您好，订房或加开房间需求暂未纳入自助标准知识，建议直接转前台人工协助办理。",
        "开票需求": "您好，为保证开票信息准确，建议由前台或短信链接继续收集开票信息后处理。",
        "接送机需求": "您好，接送机安排需结合酒店当日服务能力确认，建议转人工协助您进一步处理。",
        "早餐咨询": "您好，早餐信息建议补充到标准知识中，至少包含地点、时间和收费范围。",
        "停车咨询": "您好，停车信息建议补充为标准知识，至少包含位置、收费标准和住店客优惠规则。",
        "洗衣服务": "您好，洗衣服务建议补充取件时间、收费方式和加急规则后作为标准答案。",
        "行李服务": "您好，行李服务建议补充寄存、送取范围和时效后沉淀为标准答案。",
    }

    if cluster_type in template_map:
        return template_map[cluster_type]

    return f"您好，关于“{cluster_type}”的问题当前尚未配置标准答案，建议确认统一口径后补充知识，并在未补齐前转人工处理。"


def _collect_uncovered_cases(hotel_code: str) -> list[dict[str, str]]:
    sessions = list_conversation_details(hotel_code)
    qa_answer_map = {item.id: item.standard_answer for item in list_qa_pairs(hotel_code).items}
    draft_answer_map = {item.id: item.standard_answer for item in list_drafts(hotel_code).items}
    required_slot_cache: dict[str, list[str]] = {}
    cases: list[dict[str, str]] = []

    for session in sessions:
        for turn in session.turns:
            if turn.source == ConversationSource.FALLBACK:
                cases.append(
                    {
                        "question": turn.user_message,
                        "session_id": session.id,
                        "reason": "fallback_turn",
                    }
                )

            user_message = turn.user_message.strip()
            assistant_message = turn.assistant_message.strip()
            if not user_message or not assistant_message:
                continue

            expected_answer = None
            if turn.source == ConversationSource.QA_PAIR and turn.knowledge_id:
                expected_answer = qa_answer_map.get(turn.knowledge_id)
            elif turn.source == ConversationSource.DOCUMENT_DRAFT and turn.knowledge_id:
                expected_answer = draft_answer_map.get(turn.knowledge_id)

            expected_slots: list[str] = []
            if turn.matched_intent_type == ConversationIntentType.SERVICE:
                service_intent_id = turn.knowledge_id or session.current_service_intent_id
                if service_intent_id:
                    if service_intent_id not in required_slot_cache:
                        required_slot_cache[service_intent_id] = _required_slot_keys(hotel_code, service_intent_id)
                    expected_slots = required_slot_cache.get(service_intent_id, [])

            llm_quality = audit_conversation_turn_quality(
                user_message=user_message,
                assistant_message=assistant_message,
                matched_intent=turn.matched_intent,
                matched_intent_type=turn.matched_intent_type.value,
                source=turn.source.value,
                expected_answer=expected_answer,
                expected_slots=expected_slots,
                slot_values=turn.slot_values,
                missing_slots=turn.missing_slots,
                service_state=turn.service_state.value if turn.service_state else None,
            )
            if llm_quality.knowledge_gap:
                cases.append(
                    {
                        "question": llm_quality.suggested_uncovered_question or user_message,
                        "session_id": session.id,
                        "reason": "llm_knowledge_gap",
                    }
                )

        clarification_turn_count = len([turn for turn in session.turns if turn.clarification_reason])
        if (
            session.current_intent_type == ConversationIntentType.SERVICE
            and session.status != ConversationStatus.COMPLETED
            and session.last_user_message
            and (
                session.dialogue_state
                in {
                    ServiceDialogueState.SLOT_FILLING,
                    ServiceDialogueState.CLARIFYING,
                    ServiceDialogueState.FALLBACK,
                }
                or clarification_turn_count >= 2
            )
        ):
            cases.append(
                {
                    "question": session.last_user_message,
                    "session_id": session.id,
                    "reason": "service_unresolved",
                }
            )

    return cases


def _group_uncovered_cases(cases: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped_items: list[dict[str, Any]] = []

    for case in cases:
        question = case["question"]
        vector = _text_vector(question, size=2)
        best_group: dict[str, Any] | None = None
        best_score = 0.0

        for group in grouped_items:
            score = max(_cosine_similarity(vector, sample_vector) for sample_vector in group["vectors"])
            if score > best_score:
                best_group = group
                best_score = score

        if best_group is not None and best_score >= 0.38:
            best_group["questions"].append(question)
            best_group["vectors"].append(vector)
            best_group["sample_questions"] = _dedupe_preserve_order(best_group["questions"], limit=5)
            best_group["session_ids"] = _dedupe_preserve_order(best_group["session_ids"] + [case["session_id"]])
            best_group["source_reasons"] = _dedupe_preserve_order(best_group["source_reasons"] + [case["reason"]])
            best_group["ask_count"] += 1
            continue

        grouped_items.append(
            {
                "questions": [question],
                "vectors": [vector],
                "sample_questions": [question],
                "session_ids": [case["session_id"]],
                "source_reasons": [case["reason"]],
                "ask_count": 1,
            }
        )

    return grouped_items


def _sync_cluster_records(
    hotel_code: str,
    *,
    task_id: str,
    grouped_items: list[dict[str, Any]],
) -> list[UncoveredClusterRecord]:
    existing_items = _uncovered_cluster_store.setdefault(hotel_code, [])
    updated_clusters: list[UncoveredClusterRecord] = []

    for group in grouped_items:
        base_cluster_type = _infer_cluster_type(group["sample_questions"])
        llm_cluster = summarize_uncovered_cluster(group["sample_questions"], ask_count=group["ask_count"])
        cluster_type = llm_cluster.cluster_type or base_cluster_type
        suggested_question = llm_cluster.suggested_question or _suggest_cluster_question(
            base_cluster_type, group["sample_questions"]
        )
        suggested_answer = llm_cluster.suggested_answer or _suggest_cluster_answer(base_cluster_type)
        cluster_key = _normalize_text(base_cluster_type)
        existing = next((item for item in existing_items if item.cluster_key == cluster_key), None)

        if existing is None:
            cluster = build_uncovered_cluster_record(
                hotel_code=hotel_code,
                task_id=task_id,
                cluster_key=cluster_key,
                cluster_type=cluster_type,
                suggested_question=suggested_question,
                suggested_answer=suggested_answer,
                ask_count=group["ask_count"],
                sample_questions=_dedupe_preserve_order(group["sample_questions"], limit=5),
                session_ids=_dedupe_preserve_order(group["session_ids"]),
                source_reasons=_dedupe_preserve_order(group["source_reasons"]),
            )
            _replace_cluster(hotel_code, cluster)
            updated_clusters.append(cluster)
            continue

        cluster = existing.model_copy(
            update={
                "task_id": task_id,
                "cluster_type": cluster_type,
                "suggested_question": suggested_question,
                "suggested_answer": suggested_answer,
                "ask_count": group["ask_count"],
                "sample_questions": _dedupe_preserve_order(group["sample_questions"], limit=5),
                "session_ids": _dedupe_preserve_order(group["session_ids"]),
                "source_reasons": _dedupe_preserve_order(group["source_reasons"]),
                "updated_at": datetime.now(UTC),
            }
        )
        _replace_cluster(hotel_code, cluster)
        updated_clusters.append(cluster)

    return updated_clusters


def _build_cluster_findings(
    task: QualityTaskRecord,
    clusters: list[UncoveredClusterRecord],
) -> list[QualityFindingRecord]:
    findings: list[QualityFindingRecord] = []

    for cluster in clusters:
        findings.append(
            build_quality_finding_record(
                task_id=task.id,
                category=QualityFindingCategory.UNCOVERED_CLUSTER,
                severity=QualityFindingSeverity.MEDIUM,
                subject_type="cluster",
                subject_id=cluster.id,
                subject_name=cluster.cluster_type,
                title=f"发现未覆盖问题聚类：{cluster.cluster_type}",
                detail=(
                    f"累计提问 {cluster.ask_count} 次，涉及 {len(cluster.session_ids)} 个会话。"
                    f"建议入库问题：{cluster.suggested_question}"
                ),
                suggestion="建议将该聚类转为知识草稿，补充标准答案并人工审核后发布。",
                evidence=[cluster.suggested_question, *cluster.sample_questions],
            )
        )

    return findings


def _build_task_result(
    task: QualityTaskRecord,
) -> tuple[
    list[QualityFindingRecord],
    dict[str, Any],
    list[SessionAuditRowRead],
    list[QualityBusinessOpportunityRecord],
    QualityBusinessOpportunitySummaryRead,
]:
    if task.task_type == QualityTaskType.KNOWLEDGE_AUDIT:
        findings, metrics = _audit_knowledge(task)
        return findings, metrics, [], [], QualityBusinessOpportunitySummaryRead()

    if task.task_type == QualityTaskType.SESSION_AUDIT:
        return _audit_sessions(task)

    cases = _collect_uncovered_cases(task.hotel_code)
    grouped_items = _group_uncovered_cases(cases)
    clusters = _sync_cluster_records(task.hotel_code, task_id=task.id, grouped_items=grouped_items)
    findings = _build_cluster_findings(task, clusters)
    llm_gap_case_count = len([item for item in cases if item.get("reason") == "llm_knowledge_gap"])
    metrics = {
        "cluster_count": len(clusters),
        "uncovered_message_count": len(cases),
        "llm_gap_case_count": llm_gap_case_count,
    }
    return findings, metrics, [], [], QualityBusinessOpportunitySummaryRead()


def list_quality_tasks(hotel_code: str) -> QualityTaskListResponse:
    items = sorted(
        _quality_task_store.get(hotel_code, []),
        key=lambda item: item.created_at,
        reverse=True,
    )
    return QualityTaskListResponse(items=items, total=len(items))


def _build_running_task(hotel_code: str, payload: QualityTaskCreate) -> QualityTaskRecord:
    task = build_quality_task_record(
        hotel_code,
        task_type=payload.task_type,
        task_name=payload.task_name or _default_task_name(payload.task_type),
        scope_note=payload.scope_note,
        session_started_from=payload.session_started_from,
        session_started_to=payload.session_started_to,
    )
    return task.model_copy(update={"status": QualityTaskStatus.RUNNING})


def _execute_quality_task(task: QualityTaskRecord) -> QualityTaskRecord:
    try:
        findings, metrics, session_audit_rows, business_opportunities, business_opportunity_summary = _build_task_result(task)
        summary = _build_summary(findings, metrics)
        completed_task = task.model_copy(
            update={
                "status": QualityTaskStatus.COMPLETED,
                "summary": summary,
                "finding_count": len(findings),
                "completed_at": datetime.now(UTC),
            }
        )
        _quality_finding_store[task.id] = findings
        _session_audit_row_store[task.id] = session_audit_rows
        _business_opportunity_store[task.id] = business_opportunities
        _business_opportunity_summary_store[task.id] = business_opportunity_summary
        _replace_task(task.hotel_code, completed_task)
        return completed_task
    except Exception:  # pragma: no cover - defensive runtime safeguard
        failed_task = task.model_copy(
            update={
                "status": QualityTaskStatus.FAILED,
                "completed_at": datetime.now(UTC),
            }
        )
        _quality_finding_store[task.id] = []
        _session_audit_row_store[task.id] = []
        _business_opportunity_store[task.id] = []
        _business_opportunity_summary_store[task.id] = QualityBusinessOpportunitySummaryRead()
        _replace_task(task.hotel_code, failed_task)
        return failed_task


def _run_quality_task_in_background(task: QualityTaskRecord) -> None:
    _execute_quality_task(task)


def create_quality_task(hotel_code: str, payload: QualityTaskCreate) -> QualityTaskRead:
    task = _build_running_task(hotel_code, payload)
    _replace_task(hotel_code, task)

    return _execute_quality_task(task)


def create_quality_task_async(hotel_code: str, payload: QualityTaskCreate) -> QualityTaskRead:
    task = _build_running_task(hotel_code, payload)
    _replace_task(hotel_code, task)

    worker = threading.Thread(
        target=_run_quality_task_in_background,
        args=(task,),
        name=f"quality-task-{task.id[:8]}",
        daemon=True,
    )
    worker.start()

    return task


def get_quality_task_detail(hotel_code: str, task_id: str) -> QualityTaskDetailRead:
    task = _get_task(hotel_code, task_id)
    return QualityTaskDetailRead(
        **task.model_dump(),
        findings=_quality_finding_store.get(task_id, []),
        session_audit_rows=_session_audit_row_store.get(task_id, []),
        business_opportunities=_business_opportunity_store.get(task_id, []),
        business_opportunity_summary=_business_opportunity_summary_store.get(
            task_id,
            QualityBusinessOpportunitySummaryRead(),
        ),
    )


def list_uncovered_clusters(hotel_code: str) -> UncoveredClusterListResponse:
    items = sorted(
        _uncovered_cluster_store.get(hotel_code, []),
        key=lambda item: (item.ask_count, item.updated_at),
        reverse=True,
    )
    return UncoveredClusterListResponse(items=items, total=len(items))


def convert_cluster_to_draft(hotel_code: str, cluster_id: str) -> ClusterConvertToDraftResponse:
    cluster = _get_cluster(hotel_code, cluster_id)
    draft = None

    if cluster.linked_draft_id is not None:
        draft = next((item for item in list_drafts(hotel_code).items if item.id == cluster.linked_draft_id), None)

    if draft is None:
        draft = create_external_draft(
            hotel_code,
            source_document_id=f"cluster:{cluster.id}",
            source_document_name="未覆盖问题聚类",
            question=cluster.suggested_question,
            standard_answer=cluster.suggested_answer,
            tags=["quality_cluster", "uncovered"],
        )

    updated_cluster = cluster.model_copy(
        update={
            "coverage_status": ClusterCoverageStatus.CONVERTED_TO_DRAFT,
            "linked_draft_id": draft.id,
            "updated_at": datetime.now(UTC),
        }
    )
    _replace_cluster(hotel_code, updated_cluster)
    return ClusterConvertToDraftResponse(cluster=updated_cluster, draft=draft)
