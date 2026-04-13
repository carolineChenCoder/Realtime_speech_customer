from app.core.config import settings
from app.services import llm_gateway
from app.services.llm_gateway import (
    arbitrate_primary_route_with_llm,
    analyze_business_opportunity_from_turn,
    analyze_contextual_user_intent,
    audit_conversation_turn_quality,
    detect_service_intent_and_slots_with_llm,
    extract_document_qa_pairs,
    extract_document_qa_pairs_from_facts,
    extract_service_slots_with_llm,
    generate_consultation_answer_from_context,
    polish_document_qa_pairs,
    rewrite_consultation_answer,
    summarize_uncovered_cluster,
)


def test_rewrite_returns_empty_when_standard_answer_is_empty() -> None:
    result = rewrite_consultation_answer("洗衣房在哪里", "   ")

    assert result.answer == ""
    assert result.provider is None
    assert result.model is None
    assert result.strategy == "empty_standard_answer"
    assert result.error == "empty_standard_answer"


def test_analyze_contextual_user_intent_rule_uses_history_anchor() -> None:
    result = analyze_contextual_user_intent(
        user_message="几点啊",
        history_turns=[
            ("早餐在哪里", "酒店早餐在2楼长泖自助餐厅。"),
            ("好的，谢谢", "不客气。"),
        ],
    )

    assert result.intent_type == "consultation"
    assert result.consultation_query == "早餐在哪里；补充追问：几点啊"
    assert result.strategy == "rule_based_contextual_intent"


def test_analyze_contextual_user_intent_rule_uses_history_anchor_for_current_availability() -> None:
    result = analyze_contextual_user_intent(
        user_message="现在可以去吗",
        history_turns=[
            ("长泖餐厅在几楼", "长泖餐厅位于酒店2楼。"),
            ("好的", "不客气。"),
        ],
    )

    assert result.intent_type == "consultation"
    assert result.consultation_query == "长泖餐厅在几楼；补充追问：现在可以去吗"
    assert result.strategy == "rule_based_contextual_intent"


def test_analyze_contextual_user_intent_fast_path_for_non_ambiguous_message() -> None:
    result = analyze_contextual_user_intent(
        user_message="早餐在哪个楼层",
        history_turns=[
            ("我想了解早餐", "好的，请问您想知道位置还是时间？"),
            ("先告诉我位置", "好的。"),
        ],
        semantic_memory_summary="主题:早餐；用户诉求:早餐在哪个楼层",
    )

    assert result.intent_type == "consultation"
    assert result.strategy == "rule_based_contextual_intent_fast_path"
    assert result.consultation_query == "早餐在哪个楼层"


def test_analyze_contextual_user_intent_uses_deepseek_for_ambiguous_follow_up(monkeypatch) -> None:
    original_getenv = llm_gateway.os.getenv
    monkeypatch.setattr(
        llm_gateway.os,
        "getenv",
        lambda key, default=None: None if key == "PYTEST_CURRENT_TEST" else original_getenv(key, default),
    )
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("gemini_should_not_be_called")),
    )
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (
            '{"intent_type":"consultation","consultation_query":"住店客人停车怎么收费","confidence":0.93}'
        ),
    )

    result = analyze_contextual_user_intent(
        user_message="那住店客人呢",
        history_turns=[("停车场有吗", "有的，停车场24小时开放。")],
    )

    assert result.intent_type == "consultation"
    assert result.consultation_query == "住店客人停车怎么收费"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_contextual_intent"
    assert result.error is None


def test_analyze_contextual_user_intent_falls_back_when_deepseek_key_missing(monkeypatch) -> None:
    original_getenv = llm_gateway.os.getenv
    monkeypatch.setattr(
        llm_gateway.os,
        "getenv",
        lambda key, default=None: None if key == "PYTEST_CURRENT_TEST" else original_getenv(key, default),
    )
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "")

    result = analyze_contextual_user_intent(
        user_message="那住店客人呢",
        history_turns=[("停车场有吗", "有的，停车场24小时开放。")],
    )

    assert result.intent_type == "consultation"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_missing_key_fallback"
    assert result.error == "missing_deepseek_api_key"


def test_arbitrate_primary_route_with_llm_falls_back_when_deepseek_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "")

    result = arbitrate_primary_route_with_llm(
        user_message="帮我转礼宾",
        route_scores={"service": 0.21, "transfer": 0.38, "consultation": 0.36},
        service_candidates=[
            {"intent_code": "deliver_items", "intent_name": "送物", "score": 0.21},
        ],
        consultation_candidates=[],
        transfer_candidates=[],
    )

    assert result.intent_type is None
    assert result.service_intent_code is None
    assert result.confidence == 0.0
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_missing_key_fallback"
    assert result.error == "missing_deepseek_api_key"


def test_arbitrate_primary_route_with_llm_returns_structured_decision(monkeypatch) -> None:
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (
            '{"intent_type":"service","service_intent_code":"deliver_items","confidence":0.88,'
            '"reason":"用户在明确发起送物请求"}'
        ),
    )

    result = arbitrate_primary_route_with_llm(
        user_message="送两瓶水到房间",
        route_scores={"service": 0.46, "transfer": 0.19, "consultation": 0.44},
        service_candidates=[
            {"intent_code": "deliver_items", "intent_name": "送物", "score": 0.46},
            {"intent_code": "repair", "intent_name": "维修", "score": 0.31},
        ],
        consultation_candidates=[
            {"source": "qa_pair", "title": "酒店有矿泉水吗", "score": 0.44},
        ],
        transfer_candidates=[],
    )

    assert result.intent_type == "service"
    assert result.service_intent_code == "deliver_items"
    assert result.confidence == 0.88
    assert result.reason == "用户在明确发起送物请求"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_primary_route_arbitration"
    assert result.error is None


def test_extract_service_slots_with_llm_falls_back_when_deepseek_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "")

    result = extract_service_slots_with_llm(
        intent_name="预约叫醒",
        intent_code="wakeup_appointment",
        user_message="明早八点叫醒我",
        schema_items=[
            {
                "slot_key": "wakeup_time",
                "slot_name": "叫醒时间",
                "slot_type": "datetime",
                "is_required": True,
                "allow_llm_guess": True,
                "is_multi_value": False,
                "enum_options": [],
                "validation_rules": [],
            }
        ],
        existing_slot_values={},
        history_turns=[],
        semantic_memory_summary=None,
    )

    assert result.extracted_slots == {}
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_missing_key_fallback"
    assert result.error == "missing_deepseek_api_key"


def test_extract_service_slots_with_llm_returns_filtered_schema_slots(monkeypatch) -> None:
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (
            '{"extracted_slots":{"wakeup_time":"明早八点","target_room_number":"1208","unknown_slot":"ignored"}}'
        ),
    )

    result = extract_service_slots_with_llm(
        intent_name="预约叫醒",
        intent_code="wakeup_appointment",
        user_message="明早八点叫醒1208",
        schema_items=[
            {
                "slot_key": "wakeup_time",
                "slot_name": "叫醒时间",
                "slot_type": "datetime",
                "is_required": True,
                "allow_llm_guess": True,
                "is_multi_value": False,
                "enum_options": [],
                "validation_rules": [],
            },
            {
                "slot_key": "target_room_number",
                "slot_name": "目标房号",
                "slot_type": "text",
                "is_required": False,
                "allow_llm_guess": True,
                "is_multi_value": False,
                "enum_options": [],
                "validation_rules": [],
            },
        ],
        existing_slot_values={},
        history_turns=[("我要叫醒服务", "好的，请问叫醒时间是几点呢？")],
        semantic_memory_summary="服务诉求:叫醒服务",
    )

    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_service_slot_extraction"
    assert result.error is None
    assert result.extracted_slots == {"wakeup_time": "明早八点", "target_room_number": "1208"}


def test_extract_service_slots_with_llm_includes_item_catalog_guidance_in_prompt(monkeypatch) -> None:
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")

    captured_prompt: dict[str, str] = {}

    def _fake_call(prompt: str, **kwargs: object) -> str:
        captured_prompt["value"] = prompt
        return '{"extracted_slots":{"item_name":"浴缸套"}}'

    monkeypatch.setattr(llm_gateway, "_call_deepseek_chat_completion", _fake_call)

    result = extract_service_slots_with_llm(
        intent_name="送物",
        intent_code="deliver_items",
        user_message="洗澡那个一次性的薄膜",
        schema_items=[
            {
                "slot_key": "item_name",
                "slot_name": "物品名称",
                "slot_type": "text",
                "is_required": True,
                "allow_llm_guess": True,
                "is_multi_value": False,
                "enum_options": [],
                "validation_rules": ["must_exist_in_item_catalog"],
            }
        ],
        existing_slot_values={},
        history_turns=[],
        semantic_memory_summary=None,
        item_catalog_entries=[
            {
                "item_name": "浴缸套",
                "aliases": ["浴缸膜", "浴缸薄膜"],
                "option_values": [],
            }
        ],
    )

    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_service_slot_extraction"
    assert result.error is None
    assert result.extracted_slots == {"item_name": "浴缸套"}
    assert "物品词典候选" in captured_prompt.get("value", "")
    assert "item_name=浴缸套" in captured_prompt.get("value", "")
    assert "item_name 输出候选字符串数组" in captured_prompt.get("value", "")


def test_detect_service_intent_and_slots_with_llm_falls_back_when_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "")

    result = detect_service_intent_and_slots_with_llm(
        user_message="明天8点叫我起来",
        intent_schemas=[
            {
                "intent_code": "wakeup_appointment",
                "intent_name": "预约叫醒",
                "description": "帮客人预约叫醒服务",
                "example_utterances": ["叫醒我", "预约叫醒服务"],
                "schema_items": [
                    {
                        "slot_key": "wakeup_time",
                        "slot_name": "叫醒时间",
                        "slot_type": "datetime",
                        "is_required": True,
                        "allow_llm_guess": True,
                        "is_multi_value": False,
                        "enum_options": [],
                        "validation_rules": [],
                    }
                ],
            }
        ],
    )

    assert result.intent_code is None
    assert result.confidence == 0.0
    assert result.extracted_slots == {}
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_missing_key_fallback"
    assert result.error == "missing_deepseek_api_key"


def test_detect_service_intent_and_slots_with_llm_returns_intent_and_slots(monkeypatch) -> None:
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (
            '{"intent_code":"wakeup_appointment","confidence":0.94,'
            '"extracted_slots":{"wakeup_time":"明天8点","unknown_slot":"ignored"}}'
        ),
    )

    result = detect_service_intent_and_slots_with_llm(
        user_message="明天8点叫我起来",
        intent_schemas=[
            {
                "intent_code": "wakeup_appointment",
                "intent_name": "预约叫醒",
                "description": "帮客人预约叫醒服务",
                "example_utterances": ["叫醒我", "预约叫醒服务"],
                "schema_items": [
                    {
                        "slot_key": "wakeup_time",
                        "slot_name": "叫醒时间",
                        "slot_type": "datetime",
                        "is_required": True,
                        "allow_llm_guess": True,
                        "is_multi_value": False,
                        "enum_options": [],
                        "validation_rules": [],
                    }
                ],
            },
            {
                "intent_code": "deliver_items",
                "intent_name": "运送物品",
                "description": "帮客人送物",
                "example_utterances": ["送水", "送两瓶水"],
                "schema_items": [],
            },
        ],
    )

    assert result.intent_code == "wakeup_appointment"
    assert result.confidence == 0.94
    assert result.extracted_slots == {"wakeup_time": "明天8点"}
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_service_intent_routing"
    assert result.error is None


def test_rewrite_falls_back_when_provider_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "disabled")

    result = rewrite_consultation_answer("洗衣房在哪里", "洗衣房在 3 楼，24 小时开放。")

    assert result.answer == "洗衣房在 3 楼，24 小时开放。"
    assert result.provider == "disabled"
    assert result.model is None
    assert result.strategy == "llm_disabled_direct"
    assert result.error == "provider_disabled"


def test_rewrite_falls_back_when_api_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "")

    result = rewrite_consultation_answer("洗衣房在哪里", "洗衣房在 3 楼，24 小时开放。")

    assert result.answer == "洗衣房在 3 楼，24 小时开放。"
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.strategy == "gemini_missing_key_fallback"
    assert result.error == "missing_gemini_api_key"


def test_rewrite_returns_controlled_rewrite_when_validation_passes(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda prompt, *, model_name: "您好，洗衣房在 3 楼，24 小时开放，您可以随时前往使用。",
    )

    result = rewrite_consultation_answer("洗衣房在哪里", "洗衣房在 3 楼，24 小时开放。")

    assert result.answer == "您好，洗衣房在 3 楼，24 小时开放，您可以随时前往使用。"
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.strategy == "gemini_controlled_rewrite"
    assert result.error is None


def test_rewrite_falls_back_when_gateway_raises(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "deepseek_api_key", "")

    def raise_timeout(prompt: str, *, model_name: str) -> str:
        raise RuntimeError("mock_timeout")

    monkeypatch.setattr(llm_gateway, "_call_gemini_generate_content", raise_timeout)

    result = rewrite_consultation_answer("健身房几点开门", "健身房每天早上 6 点开放，晚上 11 点关闭。")

    assert result.answer == "健身房每天早上 6 点开放，晚上 11 点关闭。"
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.strategy == "gemini_error_fallback"
    assert result.error == "mock_timeout"


def test_rewrite_uses_deepseek_when_gemini_429(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")

    def raise_429(prompt: str, *, model_name: str) -> str:
        raise RuntimeError("gemini_http_429:quota_exceeded")

    monkeypatch.setattr(llm_gateway, "_call_gemini_generate_content", raise_429)
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: "您好，健身房每天早上 6 点开放，晚上 11 点关闭。",
    )

    result = rewrite_consultation_answer("健身房几点开门", "健身房每天早上 6 点开放，晚上 11 点关闭。")

    assert result.answer == "您好，健身房每天早上 6 点开放，晚上 11 点关闭。"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_fallback_rewrite"
    assert result.error is None


def test_rewrite_falls_back_when_rewrite_missing_critical_tokens(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda prompt, *, model_name: "您好，洗衣房全天开放，欢迎使用。",
    )

    result = rewrite_consultation_answer("洗衣房在哪里", "洗衣房在 3 楼，24 小时开放。")

    assert result.answer == "洗衣房在 3 楼，24 小时开放。"
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.strategy == "gemini_validation_fallback"
    assert result.error is not None
    assert result.error.startswith("missing_critical_tokens:")


def test_generate_consultation_answer_from_context_falls_back_when_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")

    result = generate_consultation_answer_from_context(
        "早餐几点开始",
        ["文档《faq》片段：早餐每天 7 点开始供应。"],
        fallback_answer="根据知识库检索结果：早餐每天 7 点开始供应。",
    )

    assert result.answer == "根据知识库检索结果：早餐每天 7 点开始供应。"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_missing_key_fallback"
    assert result.error == "missing_deepseek_api_key"


def test_generate_consultation_answer_from_context_returns_grounded_generation(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: "您好，早餐每天早上 7 点开始供应。",
    )

    result = generate_consultation_answer_from_context(
        "早餐几点开始",
        ["文档《faq》片段：早餐每天 7 点开始供应。"],
        fallback_answer="根据知识库检索结果：早餐每天 7 点开始供应。",
    )

    assert result.answer == "您好，早餐每天早上 7 点开始供应。"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_grounded_generation"
    assert result.error is None


def test_generate_consultation_answer_from_context_includes_time_context(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")

    captured_prompt = {"value": ""}

    def fake_call_deepseek(prompt: str, **kwargs) -> str:
        captured_prompt["value"] = prompt
        return "您好，当前可以前往。"

    monkeypatch.setattr(llm_gateway, "_call_deepseek_chat_completion", fake_call_deepseek)

    result = generate_consultation_answer_from_context(
        "现在可以去吗",
        ["文档《faq》片段：泳池开放时间为 08:00-22:00。"],
        fallback_answer="根据检索结果：泳池开放时间为 08:00-22:00。",
        time_context_text="2026-04-03 22:08:38 +0800",
    )

    assert result.answer == "您好，当前可以前往。"
    assert result.strategy == "deepseek_grounded_generation"
    assert "当前系统时间（酒店本地）：2026-04-03 22:08:38 +0800" in captured_prompt["value"]


def test_generate_consultation_answer_from_context_uses_gemini_when_deepseek_fails(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "gemini-test-key")

    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (_ for _ in ()).throw(RuntimeError("deepseek_http_429:rate_limited")),
    )
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda prompt, **kwargs: "您好，早餐每天早上 7 点开始供应。",
    )

    result = generate_consultation_answer_from_context(
        "早餐几点开始",
        ["文档《faq》片段：早餐每天 7 点开始供应。"],
        fallback_answer="根据知识库检索结果：早餐每天 7 点开始供应。",
    )

    assert result.answer == "您好，早餐每天早上 7 点开始供应。"
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.strategy == "gemini_fallback_generation"
    assert result.error is None


def test_extract_document_pairs_falls_back_when_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "knowledge_extract_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "")

    result = extract_document_qa_pairs(
        "faq.txt",
        "停车场怎么收费：住店客人可免费停车。",
    )

    assert result.pairs == []
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.strategy == "gemini_missing_key_fallback"
    assert result.error == "missing_gemini_api_key"


def test_extract_document_pairs_uses_deepseek_when_configured(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "knowledge_extract_provider", "deepseek")
    monkeypatch.setattr(settings, "deepseek_extraction_model", "deepseek-reasoner")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: '[{"question":"早餐几点开始","answer":"早餐每天早上 7 点开始供应。"}]',
    )

    result = extract_document_qa_pairs(
        "faq.txt",
        "早餐几点开始？早餐每天早上 7 点开始供应。",
    )

    assert result.strategy == "deepseek_document_extract"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-reasoner"
    assert result.error is None
    assert result.pairs == [("早餐几点开始", "早餐每天早上 7 点开始供应。")]


def test_extract_document_pairs_deepseek_missing_key_fallback(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "knowledge_extract_provider", "deepseek")
    monkeypatch.setattr(settings, "deepseek_extraction_model", "deepseek-reasoner")
    monkeypatch.setattr(settings, "deepseek_api_key", "")

    result = extract_document_qa_pairs(
        "faq.txt",
        "停车场怎么收费：住店客人可免费停车。",
    )

    assert result.pairs == []
    assert result.provider == "deepseek"
    assert result.model == "deepseek-reasoner"
    assert result.strategy == "deepseek_missing_key_fallback"
    assert result.error == "missing_deepseek_api_key"


def test_extract_document_pairs_returns_pairs_when_json_is_valid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "knowledge_extract_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda prompt, **kwargs: '[{"question":"早餐几点开始","answer":"早餐每天早上 7 点开始供应。"}]',
    )

    result = extract_document_qa_pairs(
        "faq.txt",
        "早餐几点开始？早餐每天早上 7 点开始供应。",
    )

    assert result.strategy == "gemini_document_extract"
    assert result.error is None
    assert result.pairs == [("早餐几点开始", "早餐每天早上 7 点开始供应。")]


def test_extract_document_pairs_falls_back_when_json_is_invalid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "knowledge_extract_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda prompt, **kwargs: "这不是 JSON",
    )

    result = extract_document_qa_pairs(
        "faq.txt",
        "停车场怎么收费：住店客人可免费停车。",
    )

    assert result.pairs == []
    assert result.strategy == "gemini_invalid_response_fallback"
    assert result.error == "gemini_invalid_json_array"


def test_extract_document_pairs_from_facts_returns_pairs_when_json_is_valid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "knowledge_extract_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda prompt, **kwargs: (
            '[{"question":"酒店退房时间是什么时候？","answer":"酒店标准退房时间为中午 12 点。"}]'
        ),
    )

    result = extract_document_qa_pairs_from_facts(
        "faq.xlsx",
        ["酒店标准退房时间为中午12点。"],
        max_pairs=10,
    )

    assert result.strategy == "gemini_document_extract_from_facts"
    assert result.error is None
    assert result.pairs == [("酒店退房时间是什么时候？", "酒店标准退房时间为中午 12 点。")]


def test_polish_document_pairs_returns_refined_pairs_when_json_is_valid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "knowledge_extract_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_gemini_generate_content",
        lambda prompt, **kwargs: (
            '[{"question":"酒店退房时间是什么时候？","answer":"酒店标准退房时间为中午 12 点。"}]'
        ),
    )

    result = polish_document_qa_pairs(
        "faq.xlsx",
        [("酒店的退房时间是12:00", "酒店的退房时间是12:00，如果没有额外费用可直接退房。")],
        max_pairs=10,
    )

    assert result.strategy == "gemini_document_polish_pairs"
    assert result.error is None
    assert result.pairs == [("酒店退房时间是什么时候？", "酒店标准退房时间为中午 12 点。")]


def test_audit_conversation_turn_quality_falls_back_when_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")

    result = audit_conversation_turn_quality(
        user_message="我想预订一间套房",
        assistant_message="当前未命中标准知识，建议转人工跟进。",
        matched_intent="fallback",
        matched_intent_type="fallback",
        source="fallback",
    )

    assert result.strategy == "deepseek_missing_key_fallback"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.error == "missing_deepseek_api_key"
    assert result.knowledge_gap is True
    assert result.suggested_uncovered_question == "我想预订一间套房"


def test_audit_conversation_turn_quality_returns_scores_when_json_is_valid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (
            "{"
            '"answer_accuracy_score": 92,'
            '"answer_accuracy_reason": "与标准答案一致",'
            '"intent_recognition_score": 88,'
            '"intent_recognition_reason": "意图判断合理",'
            '"slot_extraction_score": 84,'
            '"slot_extraction_reason": "槽位基本齐全",'
            '"humanization_score": 90,'
            '"humanization_reason": "语气自然礼貌",'
            '"knowledge_gap": false,'
            '"knowledge_gap_reason": "",'
            '"suggested_uncovered_question": ""'
            "}"
        ),
    )

    result = audit_conversation_turn_quality(
        user_message="空调不制冷，快来修一下",
        assistant_message="好的，已为您登记维修，工程部会尽快处理。",
        matched_intent="维修",
        matched_intent_type="service",
        source="service_fsm",
        expected_slots=["device_name", "issue_description"],
        slot_values={"device_name": "空调", "issue_description": "不制冷"},
        missing_slots=[],
        service_state="slot_filling",
    )

    assert result.strategy == "deepseek_turn_quality_audit"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.error is None
    assert result.answer_accuracy_score == 92
    assert result.intent_recognition_score == 88
    assert result.slot_extraction_score == 84
    assert result.humanization_score == 90
    assert result.knowledge_gap is False


def test_audit_conversation_turn_quality_falls_back_when_json_invalid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(llm_gateway, "_call_deepseek_chat_completion", lambda prompt, **kwargs: "invalid_json")

    result = audit_conversation_turn_quality(
        user_message="早餐几点开始",
        assistant_message="您好，早餐每天 7 点开始供应。",
        matched_intent="consultation",
        matched_intent_type="consultation",
        source="qa_pair",
        expected_answer="早餐每天 7 点开始供应。",
    )

    assert result.strategy == "deepseek_invalid_response_fallback"
    assert result.error == "deepseek_invalid_json_object"


def test_summarize_uncovered_cluster_returns_summary_when_json_is_valid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (
            '{'
            '"cluster_type":"订房咨询",'
            '"suggested_question":"我想订房，应该怎么操作？",'
            '"suggested_answer":"您好，订房需求请转前台人工协助办理。"}'
        ),
    )

    result = summarize_uncovered_cluster(
        ["我要预订一间大床房", "今天还能订房吗"],
        ask_count=5,
    )

    assert result.strategy == "deepseek_cluster_summary"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.error is None
    assert result.cluster_type == "订房咨询"
    assert result.suggested_question == "我想订房，应该怎么操作？"
    assert result.suggested_answer == "您好，订房需求请转前台人工协助办理。"


def test_summarize_uncovered_cluster_falls_back_when_json_invalid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(llm_gateway, "_call_deepseek_chat_completion", lambda prompt, **kwargs: "invalid_json")

    result = summarize_uncovered_cluster(
        ["我要预订一间大床房", "今天还能订房吗"],
        ask_count=5,
    )

    assert result.strategy == "deepseek_invalid_response_fallback"
    assert result.error == "deepseek_invalid_json_object"


def test_analyze_business_opportunity_falls_back_when_deepseek_key_missing(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "")

    result = analyze_business_opportunity_from_turn(
        user_message="我想预订一间明晚的大床房",
        assistant_message="我来帮您核对房态。",
        recognized_intent="请求预定房间",
    )

    assert result.is_opportunity is True
    assert result.opportunity_type == "room_booking"
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_missing_key_keyword_fallback"
    assert result.error == "missing_deepseek_api_key"


def test_analyze_business_opportunity_returns_deepseek_result_when_json_valid(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "deepseek_model", "deepseek-chat")
    monkeypatch.setattr(settings, "deepseek_api_key", "deepseek-test-key")
    monkeypatch.setattr(
        llm_gateway,
        "_call_deepseek_chat_completion",
        lambda prompt, **kwargs: (
            "{"
            '"is_opportunity": true,'
            '"opportunity_type": "catering_order",'
            '"opportunity_name": "订餐送餐需求",'
            '"reason": "用户明确提出订餐诉求",'
            '"suggested_action": "建议推送餐单并确认送餐时间",'
            '"confidence": 0.91'
            "}"
        ),
    )

    result = analyze_business_opportunity_from_turn(
        user_message="我想订餐送到房间",
        assistant_message="好的，我先帮您登记。",
        recognized_intent="请求订餐送餐",
    )

    assert result.is_opportunity is True
    assert result.opportunity_type == "catering_order"
    assert result.opportunity_name == "订餐送餐需求"
    assert result.suggested_action == "建议推送餐单并确认送餐时间"
    assert result.confidence == 0.91
    assert result.provider == "deepseek"
    assert result.model == "deepseek-chat"
    assert result.strategy == "deepseek_business_opportunity_insight"
    assert result.error is None
