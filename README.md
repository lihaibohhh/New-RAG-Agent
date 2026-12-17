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
| 相邻正文补齐 | 在 Agent 模型输入中临时补充邻居，并对同轮多次检索的 Chunk 去重 |
| 公开信息补充 | 通过 Web 搜索补充政策、标准、行业协会和其他时效性信息 |
| 多格式交付 | 生成 Markdown、Word、Excel 等研究产物 |
| 上下文管理 | 从原始 State 派生有界轮次记忆，再按预算执行 L0–L3 投影；L0 也不等于完整原文 |
| 会话持久化 | 支持 PostgreSQL、SQLite 和 Memory Checkpointer |
| 服务接入 | 提供 Streamlit UI、FastAPI REST/SSE 和 MCP stdio |
| 安全与观测 | API Key、限流、每日 Token 预算、Prometheus 指标和成本统计 |
| 测试与评测 | FakeAgent/fakeredis 离线回归；真实检索、回答生成与 RAGAS 另行运行 |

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
    A --> CTX[Model Input Context]
    CTX -->|Read Neighbor IDs| KS

    RAG --> KS[Knowledge Service]
    MCP[MCP stdio] --> KS
    KS --> RET[BM25 + Vector + RRF + Reranker]
    RET --> CH[(Chroma: IDs + Vectors)]
    RET --> CS[(SQLite: Body + FTS5)]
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

架构边界、依赖方向和运行时策略见
[架构说明](docs/architecture.md) 与
[设计取舍](docs/design-decisions.md)。

## 快速开始

### 1. 安装

推荐 Python 3.10+，项目开发统一使用 Conda 环境 `new_agent`：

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

## 检索结果、邻居与历史记忆

Agent 的 RAG 工具目前请求 Top-3。构造模型输入时，同一用户轮次共享最多 6 个相邻正文、
2 张完整短表及 16000 字符的补充额度，并按 `chunk_id` 去重。正文只扩展一跳、页距不超过 1；
version 3 关系保留原始标题的章节边界，仅允许跨过可靠的文字页眉页脚，不跨图表、目录或隔离块。
读取时检查文档、章节、来源、质量和反向引用；预算紧张时先保留原始命中，再尝试邻居，展示仍按原阅读顺序。
`ENABLE_NEIGHBOR_CONTEXT=false` 可关闭自动补充以对比效果，同轮原始命中去重继续生效。
结构识别错误仍可能影响邻接；直接命中图片或表格不会自动扩展周边正文或整个父表。
修正范围、四份 PDF 的缓存解析回放及使用边界见[邻接修正与验证](docs/neighbor-context-validation-2026-12-16.md)。

| 层次 | 保存或发送的内容 |
|---|---|
| Knowledge Service 查询 | 原始 Top-K，正文默认截取前 800 字符、超出追加省略标记；按 ID 接口可读完整 Chunk |
| Redis 查询缓存 | 只缓存原始 Top-K 中自身重排分数达到 `CACHE_MIN_SCORE` 的 Chunk；命中可少于 K |
| Checkpoint 工具消息 | 各次原始 Top-K，经工具入 State 的字符限幅；不保存临时邻居正文 |
| 当次模型输入 | 临时邻居、同轮去重结果和预算投影；不回写原始 ToolMessage |
| 历史轮次记忆 | 原始回答与有界的原始命中摘录；目前每轮最多 3 条 RAG 摘录，每条最多 600 字符 |

不同查询的 Redis 项可以跨多轮检索共存，受 TTL 和容量策略限制，不会只保留最后一次查询。
`source_pages` 表示多页来源，`page` / `source_page` 保留兼容；旧记录缺少多页信息时不会自动修复。
L0 历史也有固定证据上限，不等于全部原文；当前没有按本轮问题自动筛选历史主题，跨用户轮次
的证据正文也没有统一去重。历史回答中的引用不代表本轮重新读取或核验了原文。

新版邻接字段由建库写入；旧版关系不会在查询时猜测升级，重新执行增量建库通常不会处理内容哈希未变的 PDF。
已有完整结构化文档可用于重算关系；仅关系元数据变化不需要重算向量。正式库尚未自动回填，重建时会生成新关系。
新的PDF建库代码通过结构化文档保留文本、单元格和图像资产，再统一生成限长检索单元；
证据目录由`INGESTION_EVIDENCE_STORE_PATH`配置，默认`./data/knowledge/evidence`。
新单元依据原始Block关系恢复正文邻接，并支持正文命中后临时补充同页直接相邻的表格。
图表检索单元携带有界的原文题注、同页章节/公司及文档主题；版面推导保留引用并标为待核验，长表优先为原始数据行保留预算。唯一标题命中后，RAG 精排结果可沿双向引用自动回取同文档同页的图表行组或图像单元；共享章节、歧义和失效引用不强行扩展，来源与查询过滤继续生效。
统一处理层在分块前标记并抑制明确的作者/联系栏、声明和评级说明、报告类型标签及跨页重复边缘文字，保留原文及过滤依据。普通小标题可合入同页正文；图表关联与单位受保护。纯噪声文档返回 `noise_only` 跳过原因，解析隔离不能被该规则掩盖；范围与实测见[轻量去噪验证](docs/ingestion-noise-validation-2026-12-16.md)。
正文相邻表格的自动补充仅接纳完整短表：每张含来源≤1200字符，每用户轮次最多2张；仅题注关联不确定不阻断结构可靠的表格，长表跳过整表自动补充，原始证据、行组检索和唯一标题回取保留。
模型可通过`query_internal_knowledge`的`table_chunk_id/table_block_id/row_start`继续读表；部分行不足以支持全表结论。
完整建库须配套新的索引、Chunk库和哈希清单。
正文和完整元数据唯一保存在SQLite，FTS5关键词索引随正文同事务更新；Chroma只保存ID、向量和必要的过滤字段。
关键词召回先选Top-K再关联正文，向量召回按命中ID批量回填SQLite正文，两路结果继续RRF融合和精排。
建库首次写入前标为`building`；全部批次的Chroma、SQLite和文件清单成功保存后才标为`ready`。
异常或非严格模式下的文件失败会留下`incomplete`；进程被终止可能留下`building`。重新执行同目录建库可重试未完成文件。
检索、Chunk查询和表格回取对未就绪库返回503；读取不执行索引构建或等待建库写锁。
源PDF保留在`KNOWLEDGE_SERVICE_INGESTION_ROOT`内，证据JSON只保存相对路径、SHA256和大小；回查时校验源文件。
证据目录保存完整结构化解析、原生JSON和质量审计。新解析默认使用 `INGESTION_IMAGE_STORAGE=deferred`，
图表及上下文视图只保存绑定源PDF指纹的页码/坐标，读图时在独立子进程中按需裁剪，图片不落盘。
`eager` 保留预生成图片模式，已有图片资产继续兼容读取；此配置不会转换或清理旧资产。
图片回取保留命中页与质量隔离约束，并在缓存命中前校验源PDF版本。源PDF必须保留且不可同名覆盖。
Compose 使用独立、无持久化的 `redis-images`（128 MiB / LFU），避免影响限流与预算Redis。
本地 `IMAGE_CACHE_REDIS_URL` 留空时关闭图片缓存；缓存故障回退到有界渲染队列。
默认最多2个渲染子进程、16个待处理不同图片，合并同图并发；144 DPI、最长边2400、最多600万像素。
冷请求承担渲染延迟；关闭/超时会终止渲染子进程。备份或迁移时需同时保留源语料。
真实响应重放、存储对照与并发回归边界见[按需图片验证记录](docs/deferred-images-validation-2026-12-16.md)。
8图真实视觉增强、重复问图及已知限制见[真实模型验收](docs/deferred-images-real-acceptance-2026-12-16.md)。
原PDF实际转换、独立Redis并发、裁剪边界及Schema修复的后续结果见[完整链路验收](docs/deferred-images-final-acceptance-2026-12-16.md)。
接线、配置与当前质量边界见[建库模块](knowledge/ingestion/README.md)。
简化初版的[最终验收](docs/ingestion-final-acceptance-2026-12-07.md)覆盖11份报告的18个原页、102次真实模型调用：26题由旧21/26到新25/26；仍有续表漏召回，正式库未重建。
旧PDF直接分块接口已经移除，Local/Docling只通过`parse_document`交付原始文档，由统一处理层生成检索单元。`ParseResult/ParsedChunk`继续作为桥接及非PDF契约。
正式PDF建库包含Local质量接管和分级准入：文档级故障整篇拒绝，局部缺陷隔离相关块，关系未确认带提示入库且不自动补表；Docling整体失败不回填早停Local。

Docling 转换、跨行匹配、列校正、图片父子候选处理及修复审计统一由 `knowledge/ingestion/` 管理。默认 Compose 的 `docling:5001` 使用 `knowledge.server:create_docling_app` 作为薄 HTTP 入口，启动建库模块的串行转换子进程；不再维护独立修复项目或第二个服务端口。固定版本校验和完整修复默认执行，`scripts/docling_validation/` 只调用同一实现做对照验证，不能替代正式建库。图片拆分成功时保留独立子图；关联失败时从原PDF重做该页段一次，撤回自定义拆图并保留Docling原生图块，表格修复及质量门槛继续生效，恢复原因进入审计与解析诊断。顶层 `repair_audit` 使用 `version=1`，原生响应和修复依据完整保留；修复表格以 `table_alignment_repaired` 标为待核验。超限跨行组按原始跨度生成行视图，完整父表保留原始单元格。当前结构见[建库模块说明](knowledge/ingestion/README.md)，历史样本结果见 [Docling 修复集成验证](docs/docling-repairs-integration-2026-12-13.md)。
Local与Docling共用目录规则：确认目录保留原始证据、默认不生成检索单元；纯目录输入主动跳过并记录哈希，避免反复解析。混合目录页的说明文字初期也不入事实索引，规则与限制见上述建库模块说明。
新PDF解析在视觉摘要前补充同页图题、图例单位及来源关联，保留关联依据和独立阅读视图；版面推导标为待核验。该步骤独立于API开关，见[图文关联验证](docs/figure-context-validation-2026-12-14.md)。
图片在关联和索引前保守过滤明显噪声；关联后优先使用图题、OCR和原文，仅在视觉开关开启时，
对有主题线索但文字不足的图片按优先级补充解释，每篇默认最多6图（失败占名额，Schema修复可能追加调用）。
不明图片保留证据，筛选依据进入审计；未增加独立视觉补跑或自动重建入口，见[筛选规则与验证](docs/figure-selection-validation-2026-12-16.md)。
当前v2补充原生图片指纹去重、保守矢量装饰过滤，以及图内图题恢复、来源关系纠正和错挂Logo的图题释放；
无数字或少字不会单独触发删除，统计数据图优先分配视觉名额，见[人工回归与新PDF验证](docs/figure-rules-v2-validation.md)。
V002的定向对照见[真实检索验收](docs/v002-real-retrieval-validation-2026-12-17.md)。目前已将图片检索输入精简接入建库向量与在线精排，
正文、OCR数值及溯源保持原样；无独立图题时保留原上下文。12图24问回归未见逐图命中次数下降，
版本管理暂未调整，旧向量不自动刷新，见[接入与多图回归](docs/image-retrieval-text-integration-2026-12-17.md)。
付费准入进一步排除零散概念词和原文已足够的图片；3份完整PDF、23页的隔离建库写入215个块，未持久化PNG。
其中1份有2个表格块被既有质量门槛隔离；本轮视觉开关开启但无候选调用，详见[完整PDF验收](docs/visual-admission-fullpdf-validation-2026-12-17.md)。
早期[真实效果评估](docs/ingestion-evaluation-2026-12-07.md)保留了当时的收益及退步；当前初版结论以随后完成的最终验收为准，历史分数不覆盖改写。
完整规则、ID 查询与重建边界见[架构说明](docs/architecture.md)，
缓存和上下文取舍见[设计取舍](docs/design-decisions.md)。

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
conda run -n new_agent python -m pytest tests/test_skills.py -q
```

邻居、跨 RAG 去重、多页引用与缓存边界的专项回归，以及真实对话的 LangSmith 验收步骤，
见[评测指南](docs/evaluation.md)。离线测试通过不代表已完成真实模型质量或延迟验收。

RAG 数据集生成、确定性检索评测和 RAGAS 流程见
[评测指南](docs/evaluation.md)。真实评测可能访问模型并产生费用。

## 目录概览

```text
src/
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
| [架构说明](docs/architecture.md) | Agent、Knowledge、RAG、会话与服务边界 |
| [配置指南](docs/configuration.md) | 模型、Token、工具预算、持久化和 Knowledge 配置 |
| [部署指南](docs/deployment.md) | Docker、健康检查、Docling、MCP 和本地运行 |
| [评测指南](docs/evaluation.md) | 离线回归、检索指标、RAGAS 和数据集审核 |
| [设计取舍](docs/design-decisions.md) | PDF 解析、检索、缓存、工具协议和上下文管理 |

## 当前边界

- 私有知识库目前覆盖半导体、能源金属、电力、教育、房地产开发、汽车零部件、互联网电商和医疗服务八个行业目录。
- 图表主导型行业报告仍需要进一步增强多模态抽取能力。
- 本地结构化PDF入口仍可能漏抽表格单元格、缺少表头标记；可选图片视觉摘要默认关闭，保留原图、OCR、模型标记和失败回退，见[图片视觉增强说明](docs/figure-vision-validation-2026-12-14.md)。
- 修复实现已收进建库模块并接入默认 Docling 部署；8份研报固定扩样、表格列校正及图文关联的历史验收见[PDF解析稳定化记录](docs/pdf-parser-stability-2026-12-14.md)。复杂跨度仍会降级为待核验，更新代码不会自动重建正式知识库。
- Agent新增同页图表目录、目标表格行读取及可选按问题看图工具，保留来源与失败降级；配置、35次真实调用及阶段验收边界见[图表读取闭环](docs/evidence-reading-loop-2026-12-14.md)。
- CPU 重排可能占据主要检索耗时；工具默认等待 150 秒，超时不等于服务端计算已经停止。
- 历史证据按出现顺序取有限条目，目录可能挤占正文；不能依赖历史回答替代原文核验。
- 空正文异常输入的去重容错、预算裁剪后的去重关联字段保留仍待补齐，正常链路已有空正文过滤。
- 自动生成的评测问题和无答案样本必须经过人工审核。
- 本地默认配置面向开发与演示；公网部署需要额外配置 HTTPS、密钥轮换和网络隔离。
- 任何研究报告都需要对关键数字、时间、来源和结论进行人工复核。

## License

MIT License
