# Backend

后端采用：

- FastAPI
- Pydantic
- SQLAlchemy 2.0
- Alembic
- Celery
- Redis
- PostgreSQL

当前阶段已完成咨询类、服务类、会话中心和质检中心的一期 MVP 后端能力。

当前 `咨询问答` 的 `rewrite_by_llm` 已接入 Gemini 受控改写逻辑：

- `fixed_script`：直接返回标准答案
- `rewrite_by_llm`：调用 Gemini 基于标准答案做受控改写
- 安全校验：最小长度检查 + 关键 token 保留检查
- 自动回退：当模型不可用、返回异常或校验不通过时，回退标准答案
- 稳定性增强：Gemini 支持重试+退避；当 Gemini 失败（含 429）时可自动切到 DeepSeek 备用模型

当前 `文档提取草稿` 解析链路：

- `.xlsx/.xlsm`：先用 `openpyxl` 提取结构化文本（避免二进制乱码）
- 文本提取后优先调用 DeepSeek（可配置为 `deepseek-reasoner`）抽取问答对（JSON）
- 当 DeepSeek 不可用或返回异常时，自动回退到规则抽取

当前 `文档 RAG 检索` 支持混合检索策略：

- 本地 n-gram 向量 + 关键词匹配 + 主题重排
- 可选接入阿里百炼 `text-embedding-v4` 语义向量（`EMBEDDING_PROVIDER=bailian`）
- 百炼异常时自动回退本地向量检索，避免链路中断
- 检索守护策略已支持酒店级后台配置（服务配置中心可编辑）：
  - 主题焦点守护开关 `focus_guard_enabled`
  - 有无一致性守护开关 `existence_consistency_guard_enabled`
  - 对象别名分组 `object_alias_groups`
  - 对象查询扩展模板 `object_query_expansion_templates`
  - 有无识别词表 `existence_query_markers / existence_negative_prefixes / existence_positive_prefixes / existence_positive_hints`

当前 `质检中心` 已接入 Gemini 质检与聚类增强：

- `会话质检`：逐轮调用 Gemini 评估
  - 回复准确性 `answer_accuracy_score`
  - 意图识别 `intent_recognition_score`
  - 槽位提取 `slot_extraction_score`
  - 回复人性化 `humanization_score`
  - 知识缺口 `knowledge_gap`
- `会话质检` 回退策略：Gemini 不可用或返回非法 JSON 时，回退规则质检，保证任务可完成
- `未覆盖聚类`：从兜底轮次、未闭环服务轮次、LLM 判定知识缺口轮次收集问题
- 聚类方式：n-gram 向量 + cosine 相似度聚类
- 聚类建议：调用 Gemini 生成 `cluster_type`、`suggested_question`、`suggested_answer`
- 转草稿：聚类转草稿时使用 `suggested_question` 作为草稿问题

模型配置可通过根目录 `.env` 或 `backend/.env` 提供，关键变量包括：

- `LLM_PROVIDER=gemini`
- `LLM_RETRY_MAX_ATTEMPTS`
- `LLM_RETRY_BACKOFF_SECONDS`
- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `LLM_TIMEOUT_SECONDS`
- `DEEPSEEK_API_KEY`
- `DEEPSEEK_BASE_URL`
- `DEEPSEEK_MODEL=deepseek-chat`
- `KNOWLEDGE_EXTRACT_PROVIDER=deepseek|gemini|auto`
- `DEEPSEEK_EXTRACTION_MODEL=deepseek-reasoner`
- `EMBEDDING_PROVIDER=local|bailian`
- `BAILIAN_API_KEY`
- `BAILIAN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`
- `BAILIAN_EMBEDDING_MODEL=text-embedding-v4`
- `BAILIAN_EMBEDDING_DIMENSION=768`
- `BAILIAN_EMBEDDING_BATCH_SIZE=24`

常见返回策略：

- `gemini_controlled_rewrite`
- `gemini_missing_key_fallback`
- `gemini_error_fallback`
- `gemini_validation_fallback`
- `gemini_turn_quality_audit`
- `gemini_cluster_summary`
- `llm_disabled_direct`
- `deepseek_fallback_rewrite`
- `deepseek_fallback_generation`
- `deepseek_error_fallback`

检索策略配置 API：

- `GET /api/v1/service-config/retrieval-strategy`
- `PUT /api/v1/service-config/retrieval-strategy`

## 本地运行

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pytest -q
.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

本地访问链接：

- API 根地址: http://localhost:8000
- Swagger: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- 健康检查: http://localhost:8000/api/v1/health

`llm_gateway` 定向测试：

```bash
.venv/bin/pytest -q tests/test_llm_gateway.py
```

## 数据库迁移

```bash
.venv/bin/alembic upgrade head
```
