# ReAct-RAG-Agent

> 面向行业与市场研究的可信证据型 ReAct-RAG Agent。

用户可以用自然语言完成：

```text
研究拆解 → 私有行业报告检索 → 公开信息补充 → 口径与来源校验 → 报告交付
```

项目支持 Markdown、Word 和 Excel 输出，并尽量保留来源文件、页码与 chunk 标识，
方便研究人员复核关键结论。

> **知识库边界**：当前私有语料由行业研究报告、行业周报/月报、策略报告、白皮书和政策解读组成。
> 研究范围以已入库行业及市场主题为准，所有结论只能建立在实际返回的可见证据上。
>
> **使用边界**：本项目是研究辅助系统，不替代分析师、会计师、律师或投资决策者。
> 模型生成的内容应在对外发布或用于重要决策前进行人工复核，不构成投资建议。

## 核心能力

| 能力 | 说明 |
|---|---|
| 可信研究工作流 | 内置行业/市场研究 Skill，约束来源、时效、统计口径、预测版本和最终质检 |
| 私有行业报告检索 | BM25 + 向量双路召回、RRF 融合、Cross-Encoder 精排 |
| 来源追溯 | 尽量保留 `source_file`、`source_page`、`source_pages` 和 `chunk_id` |
| 图表证据回查 | 从检索命中查看同页图表目录、分页读取表格；可选将原图送入主模型核验 |
| 相邻正文补齐 | 在 Agent 模型输入中临时补充邻居，并对同轮多次检索的 Chunk 去重 |
| 公开信息补充 | 通过 Web 搜索补充政策、标准、行业协会和其他时效性信息 |
| 多格式交付 | 生成 Markdown、Word、Excel 等研究产物 |
| 上下文管理 | 从原始 State 派生有界轮次记忆，再按预算执行 L0–L3 投影；L0 也不等于完整原文 |
| 会话持久化 | 支持 PostgreSQL、SQLite 和 Memory Checkpointer |
| 服务接入 | 提供 React 演示前端、Streamlit UI、FastAPI REST/SSE 和 MCP stdio |
| 安全与观测 | API Key、限流、每日 Token 预算、Prometheus 指标和成本统计 |
| 测试与评测 | FakeAgent/fakeredis 离线回归；真实检索、回答生成与 RAGAS 另行运行 |

`read_internal_evidence` 不占用 RAG 搜索次数，暂不设独立次数上限；仍保留重复调用拦截及全局工具次数、模型轮次和工具批次上限。

## 典型场景

- 从行业报告中定位市场规模、供需、价格、产业链、竞争格局、政策或技术趋势，并返回来源页码。
- 对多期行业周报、月报和策略报告进行观点演变与指标变化对比。
- 在同一请求中完成行业研究拆解、证据检索、公开信息补充和报告生成。
- 将已有行业分析整理成 Word、Markdown 报告或结构化 Excel。
- 通过 REST、SSE 或 MCP 将研究能力接入其他客户端和工作流。

推荐在单轮请求中明确研究边界，例如：

```text
请研究全球半导体设备市场：
1. 数据截止到 2026-09-26；
2. 分析市场规模、竞争格局、区域结构和三年趋势；
3. 优先使用私有行业报告与政府、监管机构、行业协会等一手来源；
4. 区分历史事实、机构预测和你的分析判断；
5. 核对关键数值、单位、年份与 CAGR；
6. 最终生成带来源的 Markdown 报告。
```

## 系统架构

```mermaid
flowchart LR
    U[User] --> WEBUI[React Frontend]
    WEBUI --> API[FastAPI]
    U --> ST[Streamlit]
    API --> A[LangGraph ReAct Agent]
    ST --> A

    A --> SK[Research Skill]
    A --> RAG[RAG Tool]
    A --> WEB[Web Search]
    A --> OUT[Word / Excel / Markdown]
    A --> EV[同页证据 / 表格续读 / 按需读图]
    EV --> KS
    A --> CTX[Model Input Context]
    CTX -->|Read Neighbor IDs| KS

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
git clone https://github.com/lihaibohhh/ReAct-RAG-Agent.git
cd ReAct-RAG-Agent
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
conda run -n new_agent python -m streamlit run scripts/streamlit_app.py

# FastAPI
conda run -n new_agent python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# MCP stdio
conda run -n new_agent python mcp_rag_server.py
```

## 证据与上下文

模型输入中的来源和页码统一保留在正文段首，不重复发送结构化来源字段；只有来源前缀、没有正文的检索条目不作为内容证据。此投影不修改原始检索结果、会话状态或内部溯源元数据。

Agent 默认请求 Top-3 检索结果；服务端正文默认截取前 800 字符，按 ID 可回读完整 Chunk。
表格和图片可从命中证据继续定位，读取表格时保留行范围、完整性与续读位置。

### 文档范围搜索与定点读取

`query_internal_knowledge` 可传 `source_file`（完整相对名称，或无歧义的文件名）/`document_id`，
以及 `page_start`、`page_end`。页码为从 1 开始的 PDF 物理页闭区间；只传起始页表示单页。
服务先解析候选 Chunk ID，再将同一集合传入 Chroma 与 FTS5，范围限制在两路 Top-K 之前生效。
复用现有索引，不临时重建 BM25，也不重新计算向量；范围为空时不会退回全库。
初版范围元数据采用只读查询，不迁移本地库；大语料可后续补充页索引。

```python
query_internal_knowledge(query="购房补贴", source_file="房地产开发/A.pdf", page_start=20, page_end=30)
read_internal_evidence(action="page", source_file="房地产开发/A.pdf", page_start=23)
read_internal_evidence(action="list", source_file="房地产开发/A.pdf", page_start=23)
```

默认允许按原有可靠的一跳关系补充同文档的跨页正文；`strict_pages=True` 排除跨范围 Chunk 并关闭该次结果的邻接扩展。
用户明确要求只核对某页时使用严格模式。按位置读取支持连续最多 5 页，返回已保存的原始解析文字、表格及质量限制，
不代表已看见图片，也不保证解析覆盖原页全部内容。`next_offset` 非空时保持返回的 `anchor_chunk_id`，按字符偏移继续调用 `action="page"`；
图表用该锚点 `action="list"` 后按 `block_id` 定向读表或读图。位置锚点只保存逻辑定位，服务端仍查库校验文档与页范围。

Knowledge HTTP 搜索接口 `POST /api/v1/retrieval/search` 接收可选 `scope` 对象，字段与上述范围相同；
范围查询暂不使用全局查询缓存，避免不同范围互相命中。新增受鉴权保护的 `POST /api/v1/page-content`，
接收 `anchor_chunk_id`、`offset`、`max_chars`，返回正文、目录、续读位置和解析限制。
现有通用 `filters` 仍为兼容的候选后过滤，文档/页范围应使用 `scope`。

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

`token` 用于实时展示普通 Agent 输出；`answer_commit` 携带经过最终校验的完整回答，客户端应以覆盖方式应用，避免被丢弃的 finalizer 候选进入界面。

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
├── tests/                  # 离线测试
└── scripts/                # Streamlit 入口、数据检查与离线处理脚本
```

## 详细文档

| 文档 | 内容 |
|---|---|
| [文档索引](docs/README.md) | 长期指南、保留的验收记录与阅读顺序 |
| [架构说明](docs/architecture.md) | Agent、Knowledge、RAG、会话与服务边界 |
| [配置指南](docs/configuration.md) | 模型、Token、工具预算、持久化和 Knowledge 配置 |
| [部署指南](docs/deployment.md) | Docker、健康检查、Docling、MCP 和本地运行 |
| [评测指南](docs/evaluation.md) | 离线回归、检索指标、RAGAS 和数据集审核 |
| [设计取舍](docs/design-decisions.md) | PDF 解析、检索、缓存、工具协议和上下文管理 |

## 当前边界

- 私有研究范围取决于实际入库语料，不保证任意行业或最新公开信息已覆盖。
- 复杂表头、跨行／跨页表格、图片与原文关联仍可能出错；结构隔离和质量提示不能代替人工核验。
- 自动补表仅接纳完整短表；长表需要显式续读，部分行不能支持全表结论。
- 历史证据按有界条目保留，尚未按当前问题统一重排或跨历史轮次去重。
- 图片暂不参与精细 Token 估算；主模型读图能力取决于所选 Provider 的图像与工具协议支持。
- 真实效果与延迟受语料、模型、设备和缓存影响；离线测试与固定样本验收不能代表全库质量。
- React 前端面向开发演示，最近会话索引保存在浏览器；API Key 方案不等同于完整用户认证体系。
- 对外部署需配置 HTTPS、密钥和网络隔离；重要结论、关键数字和引用仍需人工复核。

## License

MIT License
