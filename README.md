# 韩电售后 AI 客服 Agent

基于 **LangGraph 多图编排 + RAG** 的售后客服系统：用户问政策、查说明书、排查故障时，Agent 先识别问题类型，再从真实知识库检索依据作答；信息不足主动澄清，检索不到明确转人工，**不编造答案**。

## 功能亮点

- **多图编排**（LangGraph）：主图负责路由与澄清，`policy_agent` / `manual_agent` 两个子图各自独立处理领域问答，主图与子图之间用 Pydantic 数据契约传状态
- **混合路由**：明显命中关键词的问题走规则（快且免费），规则无法判断才交给 LLM，避免规则误判也避免全量 LLM 调用
- **澄清式问答**：槽位抽取（购买渠道 / 收货天数 / 故障类型），缺关键信息先追问，不硬答
- **RAG 带真实引用**：答案附带来源引用，检索不到或依据不足时转人工，绝不编造政策内容
- **检索质量**：混合检索（dense 语义 + sparse 关键词，RRF 融合）+ rerank 精排（rerank 服务故障时 fail-open 降级，不阻塞主链路）
- **会话可续聊**：Redis 存对话流水 + LangGraph checkpointer 持久化图状态，服务重启后同一 session_id 继续聊
- **可观测性**：X-Request-ID 贯穿日志、Prometheus HTTP 指标、健康探针、领域异常到 HTTP 状态码的集中翻译
- **评测基线**：真实评测集驱动，检索与回答准确率见下文（数字来自 `reports/evaluation/`）

## 系统架构

```mermaid
flowchart TD
    A[用户问题] --> B[prepare_turn<br/>上下文准备]
    B --> C{router<br/>规则优先 + LLM 兜底}
    C -->|缺关键信息| D[clarify<br/>澄清追问]
    C -->|政策类| E[policy_agent 子图<br/>检索政策 → 结构化分析]
    C -->|说明书类| F[manual_agent 子图<br/>检索手册 → 故障排查]
    C -->|其他| G[general_agent<br/>通用回答]
    E --> H{finalize}
    F --> H
    G --> H
    D --> H
    H --> I[回答 + 来源引用 + 转人工标记]
```

主图与子图通过 `OrchestratorState` / `PolicyAgentState` 等 Pydantic 模型交换数据，子图输出 `needs_clarification` / `should_escalate` 等结构化信号，由主图统一决策出口。

## 核心设计

### 1. 规则 + LLM 混合路由

政策类、说明书类强关键词（退货、三包、故障码、能效等级等）直接规则命中，置信度随命中数递增；规则互相冲突或完全没命中时交给 LLM 分类。**规则不猜意图**——"我这个能换吗"这类指代省略的问题会先走澄清，而不是被误判成政策问题。

### 2. 澄清优先于猜测

槽位抽取只写入用户原文明确表达的信息（购买渠道、收货天数、故障类型），不推断未知型号和日期。政策分析模型返回 `missing_slots` 非空时，主图进入澄清节点追问；用户答完再进子图继续。

### 3. RAG 不编造

- 检索不到文档 → 固定兜底话术 + 转人工
- 检索到但结构化分析失败 → 明确告知生成失败，不输出半成品
- 转人工时固定附上客服热线（400-8866-191，来自政策原文），不依赖检索是否召回到热线段落

异步链路全部真异步（embedding / rerank / LLM 流式均直接调底层异步 API），异常精确捕获并带兜底分支。

## 评测结果

数据来自 `reports/evaluation/`（评测集 47 条，检索口径 38 条）。

**检索质量（Recall@k，期望块出现在 Top-k 的比例）**

| K | Recall |
| ---: | ---: |
| 1 | 73.68% |
| 3 | 94.74% |
| 5 | 97.37% |
| 10 | 100.00% |

**回答准确率**：45/47 = **95.74%**（行为一致 + 关键词约束口径），未通过 2 条均为澄清/拒答边界 case。

**语料规模**：manual 642 块（说明书 PDF），policy 3 块（售后政策）。

## 技术栈

| 层 | 选型 |
| --- | --- |
| Agent 编排 | LangGraph（StateGraph 主图 + 子图，Redis checkpointer） |
| 服务 | FastAPI + uvicorn，SSE 流式对话 |
| LLM | DeepSeek（路由低温 0.0 保稳定，回答中温 0.2 保自然度） |
| Embedding / Rerank | 硅基流动 API（bge-m3 / bge-reranker-v2-m3） |
| 向量库 | ChromaDB |
| 会话存储 | Redis 8+（checkpoint 依赖 RedisJSON + RediSearch） |
| 前端 | Streamlit（只走 HTTP，不 import 后端内部实现） |
| 可观测性 | structlog + contextvars、prometheus-client |
| 测试 | pytest（unit / integration / e2e 三层） |
| 部署 | Docker + docker compose（api + redis） |

## 快速开始

前置：Python 3.11+，本地 Redis（`compose.yaml` 可直接起），DeepSeek 与硅基流动 API Key。

```bash
# 1. 安装依赖
uv sync

# 2. 配置：复制并填写 API Key
cp .env.dev .env.dev.local   # 填入 LLM_API_KEY / EMBEDDING_API_KEY

# 3. 启动后端（默认 127.0.0.1:8000）
APP_ENV=dev uv run uvicorn main:app --host 127.0.0.1 --port 8000

# 4. 启动前端（另开终端）
BACKEND_BASE_URL=http://127.0.0.1:8000 uv run streamlit run frontend/app.py
```

首次使用需构建知识库（把说明书 PDF 与政策文档写入向量库）：

```bash
uv run python scripts/build_knowledge_base.py
```

一键部署（自带 Redis）：

```bash
docker compose up -d
```

运行测试：

```bash
uv run pytest
```

## API 概览

会话是资源（REST），对话是动作（`/chat`），完整文档见 `http://localhost:8000/docs`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/sessions` | 创建会话 |
| GET | `/api/v1/sessions/{id}` | 查询会话元数据（含待澄清问题） |
| GET | `/api/v1/sessions/{id}/messages` | 会话对话流水 |
| POST | `/api/v1/sessions/{id}/close` | 结束会话（后续对话返回 409） |
| DELETE | `/api/v1/sessions/{id}` | 删除会话（流水 + checkpoint 一并清理） |
| POST | `/api/v1/chat` | 处理一轮对话 |
| POST | `/api/v1/chat/stream` | SSE 流式对话（meta → answer_delta* → done） |
| GET | `/health` | 健康探针（Redis + 主图就绪状态） |
| GET | `/metrics` | Prometheus 指标（可配置开关） |

一轮对话的响应包含：`response`（回答正文）、`source_citations`（来源引用）、`query_type`（路由结果）、`should_escalate`（转人工标记）、`needs_clarification` + `clarification_question`（澄清追问）。

## 项目结构

```
agent/          LangGraph 主图、子图、节点、工具与 prompts
api/            FastAPI 路由、会话管理、webhook 通知
core/           异常体系、日志（request-id 注入）、缓存、监控
llm/            LLM 客户端封装
memory/         Redis 会话存储（流水 + TTL）
rag/            PDF 解析、分块、向量库、rerank、评测脚本
frontend/       Streamlit 前端（HTTP 客户端 + 组件）
scripts/        知识库构建、RAG 评测
tests/          unit / integration / e2e 三层测试
reports/        评测报告与基线迭代记录
docs/           设计决策与交付记录
```

## 设计决策速览

几个值得展开聊的取舍（详见 `docs/`）：

- **为什么规则 + LLM 混合路由**：明显问题规则直出，省成本且结果稳定；只有规则覆盖不到才付 LLM 调用费，且 LLM 只做分类不做回答
- **为什么 rerank fail-open**：精排是锦上添花，服务故障时退回纯粗排，不能让精排挂掉拖死整个问答链路
- **为什么 embedding 关掉 tiktoken 预处理**：bge-m3 是 XLM-RoBERTa 系分词器，cl100k 的 token id 在其词表里语义完全错位（实测同文本向量余弦仅 0.275），必须发原文
- **为什么澄清不设专门端点**：澄清就是同一 session_id 的下一句话，`prepare_turn` 会带上上一轮的 `needs_clarification`，前端从会话元数据恢复现场即可
- **为什么热线放配置而不是靠检索**：热线是固定事实，不该因为 top-k 没召回那一小段就丢失用户联系方式
