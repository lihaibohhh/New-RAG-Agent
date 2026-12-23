# 系统架构说明

本文说明面向行业与市场研究的多模态 Agentic RAG 系统的模块、依赖边界和运行链路。项目首页与最小启动方式见
[README](../README.md)。

系统以文本表示进行混合检索，并按需读取原始表格和图像证据。Agent 在 ReAct 循环中选择搜索、
证据读取及文件工具；主模型读图开启后，选定原图只在模型调用边界临时加载，不写入 Checkpoint。
多模态能力覆盖文档处理与证据理解，当前不提供图像向量检索或以图搜图。

## 总体结构

```text
React → FastAPI / Streamlit
          │
          ▼
Application Runtime
    ├── AgentService
    ├── ConversationService
    ├── Tool Adapters
    └── Checkpointer
          │
          ▼
Knowledge Service HTTP API
    ├── RagService
    └── IngestionService

MCP stdio → HTTP Client → Knowledge Service
```

Agent 负责研究编排、工具选择、上下文和会话；MCP 独立连接 Knowledge Service，不加载
Agent 图、会话 Checkpointer 或行业研究 Skill。Knowledge Service 是在线知识库资源的
唯一所有者，负责检索、建库、预热和缓存失效。

## Agent 与会话

| 模块 | 职责 |
|---|---|
| `react_agent/agent/service.py` | 对外对话用例，校验 `thread_id`，封装 invoke/stream |
| `react_agent/agent/workflow/` | LangGraph 拓扑、条件路由和节点适配 |
| `react_agent/agent/contracts/` | 图状态、运行时依赖和工具能力契约 |
| `react_agent/agent/context_management/` | 轮次分段、Token 预算、协议修复、证据索引和历史压缩 |
| `react_agent/agent/policies.py` | 模型轮次、工具批次、RAG 配额和递归安全策略 |
| `react_agent/agent/model_execution.py` | 模型绑定、调用、响应和用量更新 |
| `react_agent/agent/tool_flow/` | 工具调用解析、执行、结果归一化和预算统计 |
| `react_agent/skills/` | 专业工作流的选择、缓存加载和瞬态提示注入 |
| `react_agent/conversations/` | 由 `ConversationService` 直接通过共享 Checkpointer 读取和删除会话 |
| `react_agent/runtime/container.py` | 模型、工具、会话和共享资源的应用组合根 |
| `agent_tools/` | 独立工具适配器、工具配置与共享结果协议，不反向依赖 Agent |

通用预算策略依据组合根映射的知识检索、证据读取、Web 搜索等稳定能力执行；显式范围守卫
则按已声明的搜索和读取工具参数契约检查调用，未支持范围的知识工具不能绕过检查。
`agent_tools/contracts/` 定义共享信封，`agent_tools/rag.py` 构造 RAG 结果，
`react_agent/agent/tool_flow/` 解读并限幅检索正文。工具
改名、来源字段兼容和原始 JSON 层级变化因此收口在 Runtime 与工具协议边界。

`AgentService` 不负责历史管理；`ConversationService` 不负责对话执行。FastAPI 的
Chat 和 Sessions 路由分别注入对应服务，但通过组合根共享同一个 Checkpointer。
会话管理链路保持为 `API/Streamlit → ConversationService → Checkpointer`，不再为
单一 Checkpointer 实现增设 Repository Port 和转发层。

外部调用必须提供明确的 `thread_id`。API 层再叠加用户命名空间，避免不同用户共享
默认线程或越权读取会话。

主模型读图的接线由 `runtime/container.py` 显式完成：读图配置使用局部名称
`image_config`，开启 `main_model` 模式时，将 `rag_service.read_figure_evidence`
方法直接赋给 `AgentDependencies.load_figure_evidence`。其类型
`FigureEvidenceLoader` 表示接收锚点和图块 ID 的异步可调用对象，等待后返回
`FigureEvidence` 或 `None`。`image_input.py` 使用同名参数调用它，不通过动态属性查找。
配置入口 `settings.tools.figure_reader` 和 `FIGURE_READER_*` 环境变量保持原名。

## 单轮执行链路

```text
prepare_turn
  → 按当前用户请求选择 Skill
  → call_model
  → tools
  → postprocess_tools
  → call_model / finalize_model
```

`call_model` 返回无工具调用的回答时可以直接结束。只有执行预算、连续未命中等终止条件
触发时才进入独立 `finalize_model`；有悬空工具调用时先经 `close_pending_tool_calls` 闭合。
这两条路径不是固定的“规划模型 + 总结模型”两次调用。

Skill 只在当前用户轮中选择和注入，不扩大 Runtime 已注册的工具权限。用户需要在同一轮
明确提出研究和报告交付要求。

正常终止由模型轮次、工具批次、工具重试和 RAG 调用预算控制。`RECURSION_LIMIT` 是图
异常循环的最后熔断器，不作为正常业务预算。

当预算不足以完成下一次工具链时，Agent 会禁用工具并进入最终总结。若模型已经产生工具
调用，则先写入对应 ToolMessage 闭合协议，再执行无工具的 `finalize_model`。

## 上下文与证据

每次模型调用都由 `context_management` 从完整 State 构造独立输入：

- 系统提示词和当前轮始终优先。
- 历史按完整用户轮次裁剪，避免拆散 tool call/tool result。
- RAG 工具正文可被投影或截断，但来源、页码和 chunk ID 尽量保留。
- 当前轮证据按 `chunk_id` 合并为有界证据索引。
- 跨轮来源索引只保存查询和溯源；逐轮历史记忆还可包含原始命中的有界正文摘录。
- 每次新用户输入从 Checkpoint 原始消息构建逐轮记忆，模型输入再按预算执行 L0–L3 投影。

### 历史记忆的实际保留边界

完整 State、派生记忆和最终 Input 是三个层次。原始历史 ToolMessage 仍在 Checkpoint，
不会原样逐条送入新一轮模型；模型看到的是历史用户问题、回答或摘要，以及可选的证据摘录。
历史 assistant 消息仅包含回答或摘要；历史证据先保持 `HistoricalTurnReference` 结构，
按轮次和实际压缩等级独立选取、计入预算，再在请求边界序列化为一条具名
`historical_reference` 的 user-role 参考消息，置于历史问答之前。该消息不是真实用户输入，
不参加用户轮次切分，不落入 Checkpoint 或聊天历史；真实用户原文不附加证据、不被证据裁剪。
当前轮原生 tool call/result 仍保持配对。系统提示统一解释参考资料的低信任属性；
此角色与位置调整降低格式模仿诱因，不保证消除模型复述，仍需通过回放观察输出。

| 级别 | 历史回答 | 历史证据 |
|---|---|---|
| L0 | 保留回答 | 使用派生记忆中已选中的摘录，不等于全量工具正文 |
| L1 | 保留回答 | RAG 摘录最多 240 字符，Web 摘录最多 160 字符 |
| L2 | 本地抽取式摘要 | 每轮最多一条证据，摘录最多 120 字符；无摘要时退至 L3 |
| L3 | 省略回答，保留用户问题；省略状态移至独立参考消息 | 省略证据正文 |

派生记忆本身默认每轮最多 3 条 RAG、2 条 Web 证据，跨轮合计最多 14 条证据、优先最近轮次；
L0 的 RAG 摘录也最多 600 字符。这些是代码中的固定上限，早于按 Token 预算降级。
当前每轮 RAG 摘录按工具消息出现顺序选择并去重，不按最新问题重新排序；目录或较早命中可能
占满名额，后一次检索的有效命中因此缺席。L2 摘要从历史回答抽取，不等同于原始证据核验。

`last_context_diagnostics.compression_level_counts` 表示当次输入采用的级别；仅查看
Checkpoint 中记忆的基础 `compression_level` 不能推断每次实际投影。诊断的 `history_tokens`
仅包含历史问答，历史参考消息单独计入 `historical_evidence_tokens` 和 `evidence_tokens`；
用户问题的预算不包含参考消息。旧回答中的已知完整应用证据尾部仅在派生投影中移除，
原始回答与 Checkpoint 保留不变。当前没有跨历史轮次的统一 Chunk
正文去重或问题相关性筛选，原文缺失时历史 AI 回答不能代替逐字引用依据。

历史参考消息的合成资料回放脚本为 `scripts/compare_historical_reference_context.py`：
默认只在系统临时目录生成改造前后的输入；显式添加 `--live --repeats 2` 才会执行
12 次真实模型调用（每次最多 600 输出 token），不调用搜索、不写会话库并关闭追踪。
基线使用 Git HEAD 的历史投影和系统提示，候选使用当前工作区实现；比较的是整体改造，
不能用少量未泄露样本推断泄露概率已归零或量化单个改动的因果效果。

模型输入、输出和上下文窗口之间的具体预算关系见
[配置指南](configuration.md)。

## Knowledge 模块边界

`knowledge/` 根层保存跨模块公共契约、统一配置及压平后的服务边界：

| 模块 | 边界 |
|---|---|
| `knowledge/services.py` | `RagService` 与 `IngestionService` 的对外能力契约 |
| `knowledge/settings.py` | RAG、建库、存储、服务端与客户端的唯一配置定义 |
| `knowledge/rag/` | 在线查询、混合召回、精排、缓存、评测和预热 |
| `knowledge/ingestion/` | 文档解析、OCR 路由、增量建库和索引写入 |
| `knowledge/foundation/` | 双方确实共享且不依赖内部类型的基础设施 |
| `knowledge/runtime.py` | 顶层资源生命周期与跨模块事件连接 |
| `knowledge/transport.py` | HTTP Schema 与领域对象 Codec |
| `knowledge/client.py` | 实现同一业务接口的 HTTP RAG/Ingestion 服务 |
| `knowledge/server.py` | ASGI 边界、环境组装与启动入口 |

依赖约束：

- RAG 与 Ingestion 不互相依赖。
- Transport 不依赖 FastAPI、httpx、Client、Server 或模块内部类型。
- Agent、MCP、评测和脚本直接依赖 `RagService` 或 `IngestionService`，不再经过 Runtime 视图和 service getter。
- 只有 Knowledge Service 在线进程可以打开本地 Chroma、BM25 和 Chunk Store。
- 静态导入方向由 `tests/architecture/` 使用 Python AST 校验。

## RAG 查询链路

```text
Query
  → Semantic Cache
  → BM25 + Vector 并行召回
  → RRF 融合与去重
  → Cross-Encoder Reranker
  → 请求的 Top-K chunks
  → 来源归一化
```

重排候选数、重排内部 Top-N 和最终返回 Top-K 是不同参数；Agent 工具目前请求 `top_k=3`。
查询缓存命中可以少于 K，不会为凑满数量重新召回。服务端检索响应的正文受
`RAG_MAX_CONTENT_CHARS`（默认截取前 800 字符，超出追加 `...`）限制，按 ID 读取则返回完整 Chunk。
该前缀截取早于 Agent 工具限幅，不能仅凭工具 `meta.truncated=false` 推断原始 Chunk 已完整返回。

### 文档范围搜索与定点读取

主 Agent 提供两个语义搜索入口，底层复用同一个混合检索服务：

- `search_knowledge_base(query)`：全库搜索，适合开放主题和发现报告。
- `search_document_knowledge(query, ...)`：限定文档搜索，必须提供文档定位或由调用方显式指定本轮范围。
- `read_internal_evidence(...)`：按位置或锚点读取页面、图表目录、表格行和原图，不做语义搜索。

两种搜索共用 RAG 次数预算、去重与并发控制；证据读取仍受全局工具预算约束。
旧 `create_rag_tool` / `query_internal_knowledge` 及其兼容读表参数已移除；已有调用方须迁移到上述三个入口。
MCP 工具及 Knowledge HTTP 搜索协议保持兼容，不新增第二套检索实现。

限定搜索可传 `source_file`（完整相对名称，或无歧义的文件名）/`document_id`，
以及 `page_start`、`page_end`。页码为从 1 开始的 PDF 物理页闭区间；只传起始页表示单页。
服务先解析候选 Chunk ID，再将同一集合传入 Chroma 与 FTS5，范围限制在两路 Top-K 之前生效。
复用现有索引，不临时重建 BM25，也不重新计算向量；范围为空时不会退回全库。
初版范围元数据采用只读查询，不迁移本地库；大语料可后续补充页索引。

```python
search_knowledge_base(query="房地产政策相关报告")
search_document_knowledge(query="购房补贴", source_file="房地产开发/A.pdf", page_start=20, page_end=30)
read_internal_evidence(action="page", source_file="房地产开发/A.pdf", page_start=23)
read_internal_evidence(action="list", source_file="房地产开发/A.pdf", page_start=23)
```

默认允许按原有可靠的一跳关系补充同文档的跨页正文；`strict_pages=True` 排除跨范围 Chunk 并关闭该次结果的邻接扩展。
用户明确要求只核对某页时使用严格模式。按位置读取支持连续最多 5 页，返回已保存的原始解析文字、表格及质量限制，
不代表已看见图片，也不保证解析覆盖原页全部内容。`next_offset` 非空时保持返回的 `anchor_chunk_id`，按字符偏移继续调用 `action="page"`；
图表用该锚点 `action="list"` 后按 `block_id` 定向读表或读图；已有准确 `block_id` 可直接读取。
`action="table"` / `"figure"` 缺少 `block_id` 会返回参数错误，不再悄悄退化成目录查询。
位置锚点只保存逻辑定位，服务端仍查库校验文档与页范围。

聊天 API `/api/v1/chat/invoke` 与 `/api/v1/chat/stream` 支持可选 `retrieval_scope`：

```json
{
  "message": "分析购房补贴",
  "session_id": "research-session",
  "retrieval_scope": {
    "source_file": "房地产开发/A.pdf",
    "page_start": 20,
    "page_end": 30,
    "strict_pages": true
  }
}
```

Python 调用可向 `AgentService.invoke/stream_events` 传 `retrieval_scope=DocumentScope(...)`。
执行器在本轮所有知识工具调用前补齐缺省范围，允许缩小范围，拒绝扩大范围及调用全库入口；
证据锚点核实文档与页码，失败返回 `SCOPE_VIOLATION` 或 `SCOPE_CHECK_FAILED`，不执行读取。
有效参数记录到原工具调用消息中，保留去重和审计依据。范围按轮传入，下一轮未传则清空，避免旧范围误伤新任务。

这版不从自然语言自动提取或跨轮推断范围。仅在消息中写报告名时，模型仍需选择限定入口并填写范围，
不能据此声称有程序级保障。上述强制检查只覆盖显式指定范围后的知识工具执行；
历史记忆、生成答案的引用校验和外网来源策略仍需后续独立治理，这不是权限控制机制。

Knowledge HTTP 搜索接口 `POST /api/v1/retrieval/search` 接收可选 `scope` 对象，字段与上述范围相同；
范围查询暂不使用全局查询缓存，避免不同范围互相命中。新增受鉴权保护的 `POST /api/v1/page-content`，
接收 `anchor_chunk_id`、`offset`、`max_chars`，返回正文、目录、续读位置和解析限制。
现有通用 `filters` 仍为兼容的候选后过滤，文档/页范围应使用 `scope`。

### 相邻正文补齐与查询接口

PDF 建库从原始 Block 顺序生成 `sequence_index`、`adjacency_version=3`、
`section_id` 及可选的 `previous_chunk_id / next_chunk_id`。
只有同文档、同章节、页距不超过 1 且顺序可靠的正文才能连接；允许跨过可靠的文字页眉页脚，
图表、目录、隔离块及其他被抑制内容仍会断链。读取端复核来源、质量与反向引用。
旧版关系不在查询时猜测升级，普通增量建库也不会自动重算未变文件。
位置相邻不承诺主题相同；边界回归见 `tests/test_pdf_adjacency.py` 和 `tests/test_neighbor_context_quality.py`。

PDF准入按文档和块分级：`BlockInfo.quality_state`为usable/uncertain/excluded。文档级故障拒绝整篇；局部隔离块保留原文，但不进入索引、正文邻接或父表回取；未确认表在检索与显式回取中均有提示，不自动补表。
Local重试条件独立于最终准入，早停候选不得在Docling失败后回填。审计区分accepted、accepted_with_warnings、accepted_partial及rejected；批次details.quality_files报告部分可用文件及块计数。

正文到表格只连接同页、同章节中结构可靠的相邻对象，可跨过可靠的文字页眉页脚；
关系保存为块 ID 引用，原始证据不拼入索引正文。

Agent 构造当前轮模型输入（含 Finalizer）时按 ID 临时回读；每个用户轮次共享最多
6 个正文邻居、2 张完整短表、16000 字符的补充额度，排除当前轮全部 Anchor ID 后去重。
缺失、非正文、跨来源或读取失败时不追加。

同一用户轮次中的 RAG 正文进一步按 ID 去重，Anchor 优先，同为 Anchor 优先保留更完整正文；
只剩重复内容的 ToolMessage 保留协议外壳及引用。该步骤不额外扣减 RAG 工具次数。

同一步骤只自动补充与正文显式邻接的完整短表，最多2张、每张含来源最多1200字符，合计最多2400字符，由Knowledge服务读取原始证据而不是重新解析PDF。
始终从头试读一次；结果部分截断、有续读位置或最终展示超限则跳过，不自动附加长表片段或继续读取。直接表格命中也不自动扩展父表。
公共`TableEvidence`包含行范围、完整性、来源、解析诊断和续读位置；小表完整返回，长表保留完整行组后分页。
受鉴权保护的`POST /api/v1/table-evidence`默认读取锚点对应的父表或相邻表，显式页内读取可按图表目录中的块ID定位；不允许任意路径读取。
Agent通过`read_internal_evidence(action="table", ...)`继续读取；证据读取不占RAG搜索次数，
仍受全局工具、模型轮次和工具批次预算约束，相同读取请求拦截、不同范围可续读。
显式长表读取与自动短表补充是两项独立能力。指定文档/页码访问已接入搜索及证据工具，
单位、期间与标题等复杂语义关联仍不能视作已自动核验。
预算不足时表格正文整体省略并保留重读位置，避免把半行数字作为可见证据。

缓存和 Checkpoint 工具消息保留各次原始 Top-K，仍可能含重复命中；邻居不写入工具消息或
派生证据摘录。每次输入重新扩展，历史用户轮次不扩展。恢复执行需重读当前库，Checkpoint
不保证复现知识库重建前的邻居。临时扩展受模型总预算约束，预算紧张时先尝试保留原始命中，
再添加邻居；展示仍按原阅读顺序。预算裁剪后部分去重关联字段的保留仍有待完善。

受鉴权保护的 `GET /api/v1/admin/chunks?chunk_ids=ID_A&chunk_ids=ID_B` 提供批量 ID 读取：

- 最多 100 个非空 ID，每个最多 1024 字符；不能混用 `source_file` 或非零 `offset`。
- 按请求顺序去重返回，缺失项见 `missing_chunk_ids`，`has_more=false`。
- Python 使用 `await rag_service.get_chunks_by_ids([...])`，空列表返回空元组。
- 不传 `chunk_ids` 时继续使用原有来源和偏移分页语义。

SQLite Chunk Store 是正文及完整溯源元数据的唯一持久化来源。`chunk_terms`为FTS5 contentless索引，
不再保存一份正文；`rowid`关联`chunks`。建库与查询共用`knowledge.foundation.lexical`的Jieba搜索分词、
金融词典、全半角归一化；词项编码为ASCII十六进制，避免FTS默认分词再次拆开`3.6TB/s`等型号。
FTS5使用OR匹配、BM25升序排名，先在子查询取Top-K再读取正文。默认FTS5评分与原内存算法不同。
分词指纹与编码版本写入状态表，不一致时拒绝读取或写入，需重新建库。
Chroma/HNSW仅保存Chunk ID、向量和来源/行业等必要过滤字段；原生query只取ID，
随后从SQLite按召回顺序批量读取正文和完整元数据。丢失正文视为索引不一致，不返回空正文占位。
BM25直接查询磁盘索引，不构建全量内存对象，不使用Redis序列化缓存；Redis语义查询缓存保留。
Chunk查询使用短生命周期的SQLite只读连接，不初始化表结构、切换WAL模式或持有建库写锁。
查询和预热只检查已生成的索引；缺少正式就绪状态时明确拒绝读取。

RAG 结果尽量保留：

- `source_file`
- `source_page`
- `source_pages`：连续多页和不连续多页均按实际页集合保留，不以首页替代全部来源
- `chunk_id`
- 检索和精排阶段所需的分数或轨迹

## 建库链路

```text
PDF / DOCX / TXT / Markdown / CSV / Excel
  → DocumentParsingService
  → PDF：Router → Local/Docling → ParsedDocument → 证据保存与质量检查
  → PDF：DocumentProcessor → RetrievalUnit（非PDF沿用Basic/Table Parser）
  → ParseResult / ParsedChunk
  → KnowledgeDocument
  → SQLite正文 + FTS5关键词索引（同一事务） / Chroma向量与ID
  → 发布索引变化事件
  → RAG 查询缓存失效（FTS5已在建库事务中完成更新）
```

普通文本型 PDF 使用本地解析；复杂、扫描、表格密集或多栏 PDF 可以路由到 Docling。
建库提交后由顶层组合根连接事件，不让 Ingestion 反向依赖 RAG。

建库状态由SQLite的`chunk_store_state`持久化：首次批次写入前登记`storage_schema=chunks-fts5-v1`、
`ingestion_state=building`和本次语料根目录。Chroma与SQLite依次写入，每个文件的所有Chunk成功后
才保存文件指纹；全部批次及清单提交成功才将`ingestion_state=ready`提交。
失败保留已写数据并登记`incomplete`，进程被杀则保留`building`；两库不是跨库原子事务。
重试时未完成文件重新按ID upsert，不提供从第N条Chunk继续的断点续写。最后清单已提交但状态未提交时，
同目录重新扫描、核对所有待处理文件后可收尾本系统的构建；没有来源状态的库不会自动收尾。
非严格模式的文件失败或空结果会报告`partial`并保持未就绪；正常准入的局部隔离文档仍算成功。
未就绪时检索、Chunk查询、表格锚点回取和预热明确拒绝，HTTP返回503；liveness仍只反映进程存活。

`ParsedDocument.source_pdf`为`SourcePdfRef`：语料根目录内的相对路径、SHA256、字节数及离线回退根目录。
Local和Docling都引用原始语料，不复制PDF；服务组合根注入配置目录，回查时校验目录边界、大小及哈希。
证据目录保存文档JSON、原生JSON、图表裁剪、质量审计；表格回取直接读取已保存的单元格，无需重新打开PDF。

增量建库按内容哈希跳过未变化 PDF。解析或分词规则升级需要重新解析
相应文档。完整建库应先确认目标，使用配套的 Chroma、Chunk Store 与哈希记录路径建立并验收，
不要混写新旧分块。旧 Checkpoint 缺失的 `source_pages` 也不会仅凭 Chunk ID 自动修复。

## API 与 MCP

FastAPI 提供：

- `/api/v1/chat/invoke`：非流式对话
- `/api/v1/chat/stream`：SSE 流式对话
- 会话 history/delete
- API Key、限流和每日 Token 预算
- problem+json 错误体、request_id 和 Prometheus 指标

MCP 使用 stdio 协议。默认只暴露信息查询与 RAG 能力，诊断和预热工具通过
`MCP_EXPOSE_ADMIN_TOOLS=1` 显式开启。stdout 只承载协议消息，日志进入 stderr 或
`MCP_LOG_PATH`。

## 持久化与共享资源

- Agent Checkpoint：PostgreSQL、SQLite 或 Memory。
- Redis：语义缓存、限流和预算，不保存 Agent 对话或BM25索引。
- SQLite Chunk Store：正文及完整元数据的唯一持久化来源，FTS5 随正文事务更新。
- Chroma：可重建的向量索引。
- PostgreSQL/SQLite Checkpointer：用户会话状态。

显式选择 PostgreSQL 时，依赖缺失、连接失败或初始化失败会阻止应用启动。SQLite 在
本地开发场景可以降级为 Memory，但 readiness 会报告真实后端不一致。
