# 酒店 AI 客服系统

当前仓库基于 [prd_v2.md](/Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2/vocust_ai_3/prd_v2.md) 开发，一期目标为交付文本链路 MVP。

## 当前状态

已打通的主流程：

- 咨询类知识管理：意图配置、问答 CRUD、发布/失效、Excel 导入、文档草稿提取与审核
- 服务类配置驱动：服务意图、槽位模板、意图槽位绑定、物品清单配置
- 服务意图时间策略：支持固定时效 / 循环时效，以及按时段规则配置“提槽执行 / 转人工”
- 物品清单增强：支持可选引导话术、可选值列表、可选值话术（带 `{options}` 变量）
- 物品清单模板：支持从模板预览并一键采用到当前酒店
- 物品批量导入：支持 `.xlsx/.xlsm` 批量导入并返回行级错误
- 一键信息采集表：支持模板下载、Excel 批量导入、分 Sheet 校验与入库
- 检索策略后台配置：对象别名分组、查询扩展模板、有无判断守护词表与开关
- 文本测试链路：咨询问答命中、文档草稿回退、服务 FSM（送物/维修）、多意图顺序队列、等待安抚话术与前端流式输出体验
- 上线前验证（黄金集）：支持 `xlsx/xlsm/xltx/xltm/txt/csv` 批量导入、可选期望字段严格比对（回复/意图/意图类型/来源/槽位）、服务类自动补槽续轮执行、任务历史与结果导出
- 会话中心：会话列表、分页、搜索、最近问题/回复悬浮查看、详情轮次调试信息与详细链路
- 质检中心：知识质检、会话质检、未覆盖聚类与一键转草稿
- 会话质检 LLM 评分：回复准确性、意图识别、槽位提取、人性化表达、知识缺口识别
- 未覆盖问题聚类：向量相似度聚类 + Gemini 生成建议问题/建议答案，支持一键转草稿
- 咨询问答 `rewrite_by_llm`：Gemini 受控改写 + 校验失败自动回退
- 文档 RAG 混合检索：本地关键词/向量重排，支持可选接入百炼 `text-embedding-v4` 语义向量
- 文档 RAG 标签索引：支持片段自动实体标签 + 大模型打标标签 + 人工标签编辑，标签参与召回加权（可提升 `spa` 等口语/别称场景命中）；标签管理弹窗支持搜索/筛选、批量保存/批量清空、单标签逐个删除；自动标签增加设施关键词兜底抽取（减少空标签）
- 项目概览：支持时间范围/快捷时间选择，待处理未覆盖支持“质检聚类 + 系统自发现（咨询未覆盖/服务未覆盖/服务未闭环）”

当前前端左侧导航结构：

- 首页：快速上手指导、项目概览
- 基础配置：一键信息采集表、咨询配置、转接配置、服务配置、物品清单配置
- 运行验证：文本测试、会话中心、上线前验证（黄金集）
- 质量优化：质检中心
- 数据看板：运营数据看板（建设中）

## 工程结构

- [backend](/Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2/vocust_ai_3/backend): FastAPI 后端
- [frontend](/Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2/vocust_ai_3/frontend): React + Vite 前端
- [infra](/Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2/vocust_ai_3/infra): 基础设施辅助目录
- [development_progress.md](//Users/caroline/Applications/Dropbox/Mac/Documents/work/job/huake/projects/voice_bot2/vocust_ai_3/development_progress.md): 开发计划与进度

## 本地开发

1. 复制 `.env.example` 为 `.env`
2. 安装依赖并启动后端/前端
3. 可选：如果使用 Docker，本地一键拉起 PostgreSQL、Redis、MinIO

推荐命令：

```bash
make services-up
make backend-install
make frontend-install
make backend-test
make frontend-build
make backend-dev
make frontend-dev
```

### 运行态数据持久化（新增）

- 目前会话、质检、知识、服务配置、意图管理已接入运行态持久化存储。
- 默认策略：`STATE_STORE_BACKEND=auto`
  - `APP_ENV=test` 或 pytest 环境：自动使用内存（不落盘，保证测试隔离）
  - 其他环境：自动使用 SQLite 文件库（默认路径 `backend/data/state_store.sqlite3`）
- 可显式配置：
  - `STATE_STORE_BACKEND=memory`：强制内存模式
  - `STATE_STORE_BACKEND=sqlite`：强制 SQLite 持久化
  - `STATE_STORE_SQLITE_PATH=data/state_store.sqlite3`：SQLite 文件路径（相对 `backend`）

### 启动前后端服务

建议使用两个终端窗口分别启动后端和前端：

```bash
# 终端 1（项目根目录）
make backend-dev

# 终端 2（项目根目录）
make frontend-dev
```

等价命令（不通过 Makefile）：

```bash
# 后端
cd backend
.venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 前端
cd frontend
npm run dev -- --host 0.0.0.0 --port 5173
```

### 本地访问链接

- 前端页面: http://localhost:5173
- 后端 API 根地址: http://localhost:8000
- 后端 Swagger: http://localhost:8000/docs
- 后端 ReDoc: http://localhost:8000/redoc
- 后端健康检查: http://localhost:8000/api/v1/health

## 质检能力说明（当前版本）

- `知识质检`：检查重复问答、失效知识、过期知识、短答案、待审核草稿。
- `会话质检`：逐轮调用 LLM 评分（DeepSeek 优先，Gemini 兜底），输出以下风险项：
  - `answer_accuracy_risk`（回复准确性风险）
  - `intent_recognition_risk`（意图识别风险）
  - `slot_extraction_risk`（槽位提取风险）
  - `humanization_risk`（人性化表达风险）
  - `knowledge_gap`（知识覆盖缺口）
- `未覆盖聚类`：从兜底轮次、服务未闭环、LLM 判定知识缺口问题中收集样本，通过向量相似度做聚类，并由 Gemini 生成：
  - `cluster_type`
  - `suggested_question`
  - `suggested_answer`
- 聚类转草稿时会使用 `suggested_question` 作为草稿问题，便于直接发布。

## 检索策略配置（当前版本）

- 前端入口：`服务配置` 页面新增 `检索策略` Tab。
- 支持配置项：
  - `focus_guard_enabled`：主题焦点守护开关（检索主题不一致时拦截）
  - `existence_consistency_guard_enabled`：有无一致性守护开关（防止“有/没有”答反）
  - `object_alias_groups`：对象同义词分组（如泳池/游泳池）
  - `object_group_labels`：对象分组展示名
  - `object_query_expansion_templates`：对象查询扩展模板
  - `existence_*`：有无问题标记词、肯定/否定前缀、肯定提示词
- 后端 API：
  - `GET /api/v1/service-config/retrieval-strategy`
  - `PUT /api/v1/service-config/retrieval-strategy`

## 已知限制

- 若 Docker daemon 未启动，`make services-up` 会失败。
- 若未配置百炼向量参数，RAG 将使用本地检索策略（可用但语义泛化能力弱于商用向量）。
- 当前默认是开发态数据与流程，生产化鉴权/观测/部署规范仍需补齐。

后续迭代请以 [development_progress.md](/Users/chenshuainan/Desktop/vocust_ai/development_progress.md) 为准。
