# New-RAG-Agent

> **面向行业与市场研究的多模态 Agentic RAG 系统。**

基于 LangGraph 与独立 Knowledge Service，支持私有报告混合检索、指定文档与页码精读、
表格及原图证据核验，并通过多轮工具调用完成研究问答与 Word、Excel、Markdown 产物生成。

围绕研究主题发现报告，也可以围绕一份已入库报告持续追问：

```text
主题研究：研究拆解 → 报告发现与检索 → 按需补充公开信息 → 整理证据 → 形成研究产物
报告精读：指定文档与页码 → 定向搜索 / 直接读页 → 读表 / 核验原图 → 多轮追问与计算 → 整理成稿
```

**多模态**体现在文本、结构化表格和图像证据的处理与理解；当前检索主要使用文本表示和文本向量，
原图按需读取，不提供以图搜图。**Agentic**体现在 Agent 根据任务和已有结果选择工具、继续取证、
处理失败并形成回答；当前采用单 Agent 多工具编排。

私有语料包括行业研究报告、行业周报/月报、策略报告、白皮书和政策解读，覆盖范围以实际入库内容为准。
研究结果尽量保留来源文件、页码和 Chunk 标识，便于复核；关键数字、图表解读和结论仍需人工核验，
不构成投资建议。

## 核心能力

| 能力 | 说明 |
|---|---|
| 报告发现与混合检索 | BM25 + 向量双路召回、RRF 融合、Cross-Encoder 精排，支持全库搜索与限定文档搜索 |
| 结构化文档建库 | PDF 经 Local / Docling 路由解析，统一质量检查、去噪、分块并保留图表证据；支持按内容哈希增量建库 |
| 指定报告与页码精读 | 在文档或 PDF 物理页范围内搜索，或直接读取已保存的页面文字与表格，支持按偏移续读 |
| 结构化表格取证 | 查看页内图表目录，按原文行标签或行范围读取表格，保留表头、来源、质量提示与续读位置 |
| 按需原图核验 | 开启读图后，可将选定原图交给支持图像与工具调用的主模型；跨轮追问可重新选择历史图片 |
| 多轮研究与计算 | 根据已取得证据继续追问、补充取证，并由模型核对口径、推导增幅或 CAGR 等指标 |
| 研究任务编排 | 行业研究 Skill 区分有限问答与开放研究，指导来源选择、事实/预测区分、数字核对和成稿检查 |
| 来源追溯与上下文补齐 | 保留文件、页码与 Chunk 标识，临时补充可靠的一跳正文邻居与完整短表，同轮按 Chunk ID 去重 |
| 公开信息补充 | 可选启用 Web 搜索，补充政策、行业协会和其他时效性信息；内部文件限定任务要求沿用内部证据 |
| 多格式产物生成 | 将整理后的内容生成 Word、Excel、Markdown 文件，保存到服务端配置的输出目录 |
| 多轮记忆与持久化 | 有界历史记忆与 Token 预算管理，支持 PostgreSQL、SQLite 和 Memory Checkpointer |
| 独立知识服务与多端接入 | Knowledge Service 集中管理知识库；提供 React / Streamlit、Agent REST/SSE 与 MCP 知识查询接入 |
| 执行控制与可观测性 | 工具预算、重复调用拦截、API Key、限流、每日 Token 预算、工具轨迹、用量/成本统计与 Prometheus 指标 |

来源与口径检查由提示词和 Skill 指导模型完成，不等同于自动事实审计。
显式 `retrieval_scope` 则由执行器约束本轮知识工具范围，具体入口与保障程度见[证据与上下文](#证据与上下文)。

## 典型场景

以下报告名为示例，使用时替换为已入库文档；PDF 页码均指从 1 开始的物理页码。

### 指定报告与章节精读

```text
只依据《某行业白皮书》第 20—25 页，概括两个应用场景和两个落地障碍。
逐项注明来源页码；未被证据确认的字段直接说明，不补充其他报告或外网信息。
```

### 图表核验与多轮追问

```text
首轮：查看《某行业报告》第 33 页的目标图，核对 2023 年和 2025 年的数据、单位与统计口径。
追问：重新查看上一张原图，计算增加量和增幅，区分“增加几倍”与“变为几倍”。
追问：基于已核验的可比端点计算两年 CAGR，说明它是否代表逐年实际增长相同。
```

读图需启用[在线读图配置](docs/configuration.md#agent按问题读取图表)，并使用支持相应图像协议的模型。
自然语言中的文档范围由模型选择工具执行；需要程序级限域时，通过 API 显式传入 `retrieval_scope`。

### 开放研究与多期报告对比

```text
研究半导体设备行业：先从已入库报告梳理市场规模、竞争格局与供需趋势，
对比不同时期的机构预测，保留预测发布日期、统计期间和口径。
允许联网补充时优先使用公开一手来源，区分报告事实、机构预测和分析判断。
```

### 从证据整理到研究文件

```text
将本轮已经核验的结论整理成 Word 报告，保留来源文件和页码；
将可比指标另存为 Excel，不可比或未确认的数据标为 N/A，不自行补全。
```

文件由工具生成到服务端输出目录；浏览器直接下载尚无配套接口，部署时需安排产物访问方式。
完整研究与文件生成通过 Agent 使用；MCP 当前提供 Knowledge Service 的知识查询能力。

## 系统架构

```mermaid
flowchart LR
    U[User] --> WEBUI[React Frontend]
    WEBUI --> API[FastAPI]
    U --> ST[Streamlit]
    API --> A[LangGraph ReAct Agent]
    ST --> A

    A --> SK[Research Skill]
    A --> RAG[全库搜索 / 限定文档搜索]
    A --> WEB[Web Search]
    A --> OUT[Word / Excel / Markdown]
    A --> EV[定点读页 / 表格续读 / 原图选择]
    EV --> KS
    A --> CTX[Model Input Context]
    CTX -->|Read Neighbor IDs| KS
    KS -->|按需回取原图| CTX
    CTX --> MM[主模型：文本 / 可选图像]
    MM -->|回答 / 工具调用| A

    RAG --> KS[Knowledge Service]
    MCP[MCP stdio] --> KS
    KS --> RET[BM25 + Vector + RRF + Reranker]
    RET --> CH[(Chroma: IDs + Vectors)]
    RET --> CS[(SQLite: Body + FTS5)]
    KS --> ING[Local / Docling Ingestion]
    ING --> CH
    ING --> CS
    KS --> RC[(Redis Cache)]

    A --> CP[(Checkpoint Store)]
```

核心运行链路：

```text
用户请求
  → 选择并加载匹配的 Skill
  → LangGraph ReAct 循环
  → RAG / Web / 文档工具
  → 证据整理与失败恢复
  → call_model 直接作答；或达到执行边界后进入无工具 finalize_model
  → 返回回答、来源、工具轨迹和用量
```

`finalize_model` 是预算耗尽等收口场景的独立节点，不是每次回答都会经过的额外模型调用。
MCP 直接提供 Knowledge Service 的查询能力，不经过 Agent 的研究循环或临时邻居补齐。

Knowledge Service 独占在线本地知识库资源；Agent 和 MCP 通过 HTTP 访问。
SQLite 保存正文、完整元数据和 FTS5 关键词索引，Chroma 保存 ID、向量和必要过滤字段。
RAG 与建库模块互不依赖，由 Knowledge 组合根连接共享资源与索引变更通知。

默认 Agent 工具包含 RAG、证据回取、Word、Excel 和 Markdown；Web 搜索按配置开启。
`agent_tools/sql.py` 是实验性适配器，未接入默认工具集。当前采用单 Agent 多工具编排，
内置行业研究 Skill 在当前用户轮中选择，不跨轮隐式继承。

架构边界、依赖方向和运行时策略见
[架构说明](docs/architecture.md) 与
[设计取舍](docs/design-decisions.md)。

## 快速开始

### 1. 安装

推荐 Python 3.10+；当前默认 Compose 使用 CUDA 镜像及 GPU，容器主机需具备相应运行环境。
项目开发统一使用 Conda 环境 `new_agent`：

```powershell
git clone https://github.com/lihaibohhh/New-RAG-Agent.git
cd New-RAG-Agent
conda run -n new_agent python -m pip install -e . --group dev
```

以下命令均在包含 `pyproject.toml`、`README.md` 和 `docker-compose.yml` 的项目根目录执行。
若代码被放在其他仓库的 `src/` 子目录，应进入该子目录；不应额外进入不存在的 `src/`。

### 2. 配置

复制示例配置：

```powershell
Copy-Item .env.example .env
```

至少配置模型密钥、Knowledge Service 和持久化后端。示例：

```env
MODEL=deepseek/deepseek-flash
DEEPSEEK_API_KEY=your_deepseek_api_key
TAVILY_API_KEY=your_tavily_api_key

RAG_RUNTIME_MODE=remote
KNOWLEDGE_SERVICE_URL=http://127.0.0.1:8001
KNOWLEDGE_SERVICE_API_KEY=replace-with-a-random-secret

CHECKPOINT_BACKEND=sqlite
CHECKPOINT_DB_PATH=./data/agent-state/agent_checkpoints.sqlite3
REDIS_URL=redis://127.0.0.1:6379/0
```

Tavily 用于启用联网搜索时；PostgreSQL 是可选后端，Compose 不会自动部署 PostgreSQL。
需要它时设置 `CHECKPOINT_BACKEND=postgres` 并配置连接串；容器访问宿主数据库的方式见部署指南。

不要提交包含真实密钥的 `.env`。完整参数说明见
[配置指南](docs/configuration.md)。

### 3. Docker Compose 启动

```powershell
docker compose config --quiet
docker compose build knowledge-service agent-app agent-web
docker compose up -d redis knowledge-service agent-api agent-web
docker compose ps
```

服务地址：

- React 演示前端：`http://localhost:3000`
- Streamlit（可选，另执行 `docker compose up -d agent-app`）：`http://localhost:8501`
- FastAPI Swagger：`http://localhost:8010/docs`
- Knowledge Service 就绪检查：`http://localhost:8001/api/v1/health/ready`

首次部署、离线模型缓存和 Docling 建库流程见
[部署指南](docs/deployment.md)。

### 4. 本地启动

Agent 本地启动仍需可用的远程 Knowledge Service。也可单独启动本地 Knowledge 进程，
但不要与容器同时打开相同存储目录：

```powershell
# Knowledge Service（设置其 Redis、模型缓存和语料配置后）
conda run -n new_agent python -m uvicorn knowledge.server:app --host 127.0.0.1 --port 8001

# Streamlit
conda run -n new_agent python -m streamlit run entrypoints/streamlit_app.py

# FastAPI
conda run -n new_agent python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# MCP stdio
conda run -n new_agent python -m entrypoints.mcp_rag_server
```

## 证据与上下文

模型输入中的来源和页码统一保留在正文段首，不重复发送结构化来源字段；只有来源前缀、没有正文的检索条目不作为内容证据。此投影不修改原始检索结果、会话状态或内部溯源元数据。

Agent 默认请求 Top-3 检索结果；服务端正文默认截取前 800 字符，按 ID 可回读完整 Chunk。
表格和图片可从命中证据继续定位，读取表格时保留行范围、完整性与续读位置。

### 文档范围搜索与定点读取

| 入口 | 用途 |
|---|---|
| `search_knowledge_base(query)` | 全库搜索，发现报告与相关证据 |
| `search_document_knowledge(query, ...)` | 限定文档与可选页范围的语义搜索 |
| `read_internal_evidence(...)` | 按文档位置或锚点读页、查看目录、读表、选择原图，不做语义搜索 |

限定搜索在两路召回的 Top-K 之前约束候选，范围为空不会回退全库。
页码采用从 1 开始的 PDF 物理页闭区间；定点读页支持连续最多 5 页，并可按返回偏移续读。
`strict_pages=True` 排除跨范围 Chunk，同时关闭该次检索结果的邻接扩展。

聊天 API 的 `retrieval_scope` 和 `AgentService` 的同名参数可显式指定本轮知识范围，
执行器拒绝扩大范围。React 界面与 `api/client.py` 轻量客户端尚未提供该参数入口；
自然语言提及报告名或页码仍依赖模型选择正确工具。范围按轮传入，不跨轮隐式继承，
也不替代权限控制、历史记忆治理或最终引用审计。

两种搜索共享 RAG 次数预算；证据读取不占 RAG 搜索次数，暂不设独立次数上限，
仍受重复调用检查、全局工具次数、模型轮次与工具批次上限约束。
工具参数、API 范围示例、续读协议及旧入口迁移见[架构说明](docs/architecture.md#文档范围搜索与定点读取)。

- **当前轮补充**：按可靠关系临时读取一跳相邻正文及完整短表，同轮按 Chunk ID 去重。
  每用户轮次最多补充 6 个正文邻居、2 张短表，总补充额度 16000 字符；短表每张含来源不超过 1200 字符。
- **历史记忆**：完整工具消息保存在 Checkpoint；新一轮模型接收有界历史记忆及 L0–L3 预算投影。
  L0 也不等于全部原文，历史引用不代表本轮重新读取或核验。
- **按需读图**：开启 `FIGURE_READER_ENABLED=true`、`FIGURE_READER_MODE=main_model` 后，
  选定原图可临时送入支持图像与工具调用的主模型。会话只保存引用，历史图片需显式重新选择。
- **缓存与持久化**：Redis 缓存原始查询结果；临时邻居和图片字节不回写原始工具消息。

完整规则及限制见[架构说明](docs/architecture.md)；
读图配置见[配置指南](docs/configuration.md)。

## 建库与存储

PDF 经 Local／Docling 路由解析为结构化文本、表格和图片证据，再统一执行质量检查、
去噪、图文关联和限长分块；其他支持格式包括 DOCX、TXT、Markdown、CSV 和 Excel。

- 原始结构化证据独立保存，检索正文保留来源与质量提示；不确定表格不能按已确认数据使用。
- SQLite 正文与 FTS5 同事务更新；Chroma 与 SQLite 之间不是跨库原子事务。
  建库使用 `building / incomplete / ready` 状态，未就绪库的在线读取返回 503。
- 增量建库按内容哈希跳过未变化文件。解析、分词或检索表示升级不会自动刷新已有索引。
- 图片默认按源 PDF 的位置按需裁剪，不持久化 PNG；源 PDF 必须保留，回取时校验文件指纹。
  建库视觉摘要与在线按问题读图分别配置。

建库入口、Docling 修复、证据保留和质量门槛见[建库模块](knowledge/ingestion/README.md)；
部署、备份及重建注意事项见[部署指南](docs/deployment.md)。

## API 示例

以下 curl 示例使用本地进程的 8000 端口；使用上述 Compose 服务时改为 8010。

非流式调用：

```bash
curl -X POST http://localhost:8000/api/v1/chat/invoke \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    "message": "研究半导体行业供需变化，并给出来源",
    "session_id": "demo-session"
  }'
```

SSE 流式端点为 `POST /api/v1/chat/stream`，事件类型包括：

```text
token | answer_commit | tool_call | tool_result | usage | done | error
```

`token` 用于实时展示普通 Agent 输出；`answer_commit` 携带写入最终 State 的完整回答，客户端应以覆盖方式应用，避免被丢弃的 finalizer 候选进入界面。
finalizer 的校验针对空回答、工具调用与协议泄漏等问题，不代表回答已经通过事实、计算或引用正确性审计。

`tool_result.ok` 同时识别工具结果中的 `ok=false` 和 `ToolMessage` 执行异常状态。
`done.ttft_ms` 记录首次向客户端推送文本的耗时；没有增量文本时以 `answer_commit` 为准，最终提交不会覆盖已记录的首字时间。

项目同时在 `api/client.py` 提供轻量异步客户端。`stream_text` 适合仅消费增量文本；
需要与前端一致地覆盖最终回答、展示工具轨迹和用量时，应使用 `stream_events` 处理
`answer_commit` 等事件：

```python
import asyncio
import os

from api.client import ResearchAgentClient


async def main() -> None:
    async with ResearchAgentClient(
        base_url="http://127.0.0.1:8010",
        api_key=os.environ["API_API_KEY"],
    ) as client:
        async for text in client.stream_text(
            "研究半导体行业供需变化，并给出来源",
            session_id="demo-session",
        ):
            print(text, end="", flush=True)


asyncio.run(main())
```

健康检查与指标：

```bash
curl http://localhost:8000/api/v1/health
curl http://localhost:8000/api/v1/metrics
```

## 测试

普通回归测试不访问真实 LLM、Redis 或外网：

```powershell
conda run -n new_agent python -m pytest tests/api -q
conda run -n new_agent python -m pytest tests/architecture -q
conda run -n new_agent python -m pytest tests/test_skills.py -q
```

邻居、跨 RAG 去重、多页引用与缓存边界的专项回归，以及真实对话的 LangSmith 验收步骤，
见[评测指南](docs/evaluation.md)及[测试目录说明](tests/README.md)。离线测试通过不代表已完成真实模型质量或延迟验收。

RAG 数据集生成、确定性检索评测和 RAGAS 流程见
[评测指南](docs/evaluation.md)。真实评测可能访问模型并产生费用。

## 目录概览

```text
./
├── api/                    # FastAPI、鉴权、限流、指标和版本化路由
├── frontend/               # React + TypeScript + Vite 演示前端与 Nginx 容器
├── knowledge/
│   ├── services.py         # RagService / IngestionService 公共接口
│   ├── settings.py         # Knowledge 统一配置模型与环境投影
│   ├── runtime.py          # Knowledge 组合根与共享资源
│   ├── client.py           # 远程 RagService / IngestionService 实现
│   ├── transport.py        # 中立 HTTP Schema 与 Codec
│   ├── server.py           # Knowledge Service ASGI 入口
│   ├── rag/                # 在线检索、缓存、精排和评测
│   └── ingestion/          # 文档解析和增量建库
├── react_agent/
│   ├── agent/              # Agent 状态、工作流、策略和上下文管理
│   ├── skills/             # 内置研究工作流
│   ├── conversations/      # 会话契约与 Checkpointer
│   └── runtime/            # 应用组合根与生命周期
├── agent_tools/            # RAG、Web、文档工具适配器、实验性 SQL 模块及共享协议
├── mcp_service/            # MCP stdio 适配器
├── eval/                   # 数据集与 RAGAS 评测
├── entrypoints/            # Streamlit、MCP、PDF 质检与财务抽取入口
└── tests/                  # 离线回归；manual/ 为显式手工验收
```

## 详细文档

| 文档 | 内容 |
|---|---|
| [文档索引](docs/README.md) | 架构、配置、部署和评测指南 |
| [架构说明](docs/architecture.md) | Agent、Knowledge、RAG、会话与服务边界 |
| [配置指南](docs/configuration.md) | 模型、Token、工具预算、持久化和 Knowledge 配置 |
| [部署指南](docs/deployment.md) | Docker、健康检查、Docling、MCP 和本地运行 |
| [评测指南](docs/evaluation.md) | 离线回归、检索指标、RAGAS 和数据集审核 |
| [设计取舍](docs/design-decisions.md) | PDF 解析、检索、缓存、工具协议和上下文管理 |

## 当前边界

- 私有研究范围取决于实际入库语料，不保证任意行业或最新公开信息已覆盖。
- 文本、表格与图像证据支持多模态研究；当前没有以图搜图、独立数值审计或全文阅读完成性保证。
- 复杂表头、跨行／跨页表格、图片与原文关联仍可能出错；结构隔离和质量提示不能代替人工核验。
- 自动补表仅接纳完整短表；长表需要显式续读，部分行不能支持全表结论。
- 历史证据按有界条目保留，尚未按当前问题统一重排或跨历史轮次去重。
- 图片暂不参与精细 Token 估算；主模型读图能力取决于所选 Provider 的图像与工具协议支持。
- 真实效果与延迟受语料、模型、设备和缓存影响；离线测试与固定样本验收不能代表全库质量。
- React 前端面向开发演示，最近会话索引保存在浏览器；API Key 方案不等同于完整用户认证体系。
- 显式 `retrieval_scope` 目前通过聊天 API 或 `AgentService` 传入，React 界面与 `api/client.py` 轻量客户端尚未提供该参数入口。
- Word、Excel、Markdown 文件保存在服务端；当前未提供配套的浏览器文件下载接口。
- 对外部署需配置 HTTPS、密钥和网络隔离；重要结论、关键数字和引用仍需人工复核。

## License

MIT License
