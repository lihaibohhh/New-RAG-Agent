# 项目配置指南

Agent 工具配置的优先级为：

```text
Conda/系统环境变量 > .env > react_agent/configuration/config.yaml > 代码默认值
```

从示例文件开始：

```powershell
Copy-Item .env.example .env
```

不要提交真实密钥、数据库连接串或内部服务凭据。

这不是所有模块共用一份 YAML 的全局规则。Agent 编排参数由 `react_agent/agent/config.py`
读取环境覆盖；Knowledge 的模型和环境投影只在 `knowledge/settings.py` 定义，不读取
Agent 工具 YAML。Compose 的 `environment` 还会覆盖 `env_file` 同名值，例如知识库容器
固定使用 `RAG_DEVICE=cpu`，不能仅修改 `.env` 就假定已启用 GPU。

## 模型配置

常用参数：

| 参数 | 作用 |
|---|---|
| `MODEL` | 模型标识，例如 `.env.example` 中的 `deepseek/deepseek-flash`；实际部署以配置为准 |
| `OPENAI_API_KEY` / `DEEPSEEK_API_KEY` | Provider 密钥 |
| `LLM_TEMPERATURE` | 生成温度 |
| `LLM_MAX_TOKENS` | 单次模型调用的最大输出 Token |
| `LLM_CONTEXT_WINDOW_TOKENS` | 模型实际上下文窗口，用于本地预算计算 |
| `LLM_TIMEOUT` | 模型请求超时 |
| `LLM_RETRIES` | Provider 调用重试次数 |

输出限制会按 Provider 映射：OpenAI 使用 `max_completion_tokens`，DeepSeek 兼容接口
使用 `max_tokens`，Anthropic 使用原生 `max_tokens`。

## 输入与历史 Token

| 参数 | 作用 |
|---|---|
| `MAX_HISTORY_TOKENS` | 为会话历史分配的估算 Token 子预算 |
| `MAX_INPUT_TOKENS` | 单次模型输入的本地估算总上限 |
| `MODEL_INPUT_TARGET_TOKENS` | 触发主动分级降级的软目标 |
| `HISTORY_RICH_TOKENS` | 在该预算内尽量保持 L0 丰富历史 |
| `HISTORY_EVIDENCE_TOKENS` | 历史证据正文的独立预算 |
| `HISTORY_RECENT_RICH_TURNS` | 最后降级的最近轮次数 |
| `CONTEXT_SAFETY_MARGIN_TOKENS` | 为估算误差预留的安全余量 |

配置 `LLM_CONTEXT_WINDOW_TOKENS` 时，有效输入上限取以下较小值：

```text
MAX_INPUT_TOKENS
模型窗口 - LLM_MAX_TOKENS - CONTEXT_SAFETY_MARGIN_TOKENS
```

达到 `MODEL_INPUT_TARGET_TOKENS` 后先按轮次执行 L0→L1→L2→L3 降级；
软目标无法满足时可以使用软目标与硬上限之间的余量，但绝不会越过有效输入上限。
估算器会把模型返回的 `prompt_tokens` 与本地估算持续对比，并在进程内按模型保守校准。

未配置真实模型窗口时只执行 `MAX_INPUT_TOKENS` 本地上限，不能保证满足 Provider 窗口。
当前 UTF-8 近似估算只向上校准，可能高估；日志中的 `estimated_input_tokens` 与真实
`actual_prompt_tokens` 不能混用。

`MAX_HISTORY_TOKENS` 限制历史消息投影，包括附在历史中的证据摘录；不包括系统提示词、
工具 Schema、当前轮消息和当前轮单独的证据索引。历史摘录还受 `HISTORY_EVIDENCE_TOKENS` 约束。
当前轮超过历史子预算时仍会保留，最后由总输入预算判断能否调用模型。

历史分级只作用于当次模型输入。L2 使用本地抽取的逐轮摘要，Checkpoint 保留原始消息。
L0 也已经受固定记忆上限约束：默认每轮最多 3 条 RAG 摘录、每条最多 600 字符，
跨轮证据合计最多 14 条；它不是“全部原文”模式。这些常量目前不是环境配置项。
`last_context_diagnostics` 记录实际输入级别和用量；`evidence_tokens` 只描述单独的证据索引，
历史证据计入历史消息，故该值为 0 也可能有历史摘录。

## Agent 与工具预算

| 参数 | 作用 |
|---|---|
| `MAX_MODEL_ROUNDS` | 当前用户轮内常规模型调用上限 |
| `MAX_TOOL_BATCHES` | 当前用户轮内工具批次上限 |
| `MAX_TOOL_RETRIES` | 工具失败后的恢复重试上限 |
| `RAG_CALL_LIMIT` | 当前用户轮内被接受执行的 RAG 调用上限 |
| `SEARCH_CALL_LIMIT` | 当前用户轮内联网搜索硬上限 |
| `TOTAL_TOOL_CALL_LIMIT` | 当前用户轮内全部工具调用硬上限 |
| `RAG_SOFT_CALL_LIMIT` / `SEARCH_SOFT_CALL_LIMIT` | 普通额度；其后只接受非空且未重复的新查询 |
| `RAG_MAX_PARALLEL` / `SEARCH_MAX_PARALLEL` | 每个执行波次的分能力并发上限 |
| `CONSECUTIVE_FAILURE_THRESHOLD` | RAG 连续返回无有效内容后主动终止的阈值 |
| `RECURSION_LIMIT` | LangGraph 图步骤的最后安全熔断 |
| `MAX_TOOL_OUTPUT_CHARS` | 工具进入 State 前的信封/正文限幅，优先保留协议与来源；极小预算仍需最小错误信封 |

工具配额规则：

- 成功、未命中和执行失败的 RAG 调用都会占用一次配额。
- 执行前因配额不足而被拒绝的调用不占用配额。
- 其他工具不占用 `RAG_CALL_LIMIT`，但所有工具都会占用 `TOTAL_TOOL_CALL_LIMIT`。
- 同一模型批次中的多个 RAG 调用只会放行剩余配额。
- 同轮完全相同的工具查询会在执行前拒绝，不消耗次数；连续同类错误会触发熔断。
- 连续无有效内容达到 `CONSECUTIVE_FAILURE_THRESHOLD` 后，Agent 会停止继续检索并收口。

`RECURSION_LIMIT` 必须足以容纳所配置的模型轮次和工具批次。启动时会按当前图拓扑校验：

```text
最低递归上限
= 1 个准备步骤
+ MAX_MODEL_ROUNDS
+ 3 × MAX_TOOL_BATCHES
+ 2 个闭合/总结步骤
+ 4 个安全余量
```

## 工具与语言

| 参数 | 作用 |
|---|---|
| `ENABLE_TOOLS` | Agent 工具总开关 |
| `ENABLE_WEB_SEARCH` | Web 搜索开关 |
| `TAVILY_API_KEY` | Tavily 搜索密钥 |
| `MAX_SEARCH_RESULTS` | 搜索结果上限 |
| `LANGUAGE` | 默认响应语言 |
| `TIMEZONE` | 系统时间和日期判断所用时区 |
| `OUTPUT_DIR` | 文件工具的输出目录 |

## 会话持久化

| 参数 | 作用 |
|---|---|
| `CHECKPOINT_BACKEND` | `postgres`、`sqlite` 或 `memory` |
| `CHECKPOINT_DB_PATH` | SQLite Checkpointer 路径 |
| `POSTGRES_DB_URL` | 本地 PostgreSQL 连接串 |
| `POSTGRES_DOCKER_DB_URL` | 容器访问宿主 PostgreSQL 的连接串 |
| `POSTGRES_POOL_MIN_SIZE` | 最小连接池大小 |
| `POSTGRES_POOL_MAX_SIZE` | 最大连接池大小 |
| `POSTGRES_CONNECT_TIMEOUT_SECONDS` | 连接超时 |

Redis 只承担缓存、限流和预算：

BM25固定使用`CHUNK_STORE_PATH`内的FTS5索引，无内存后端切换或Redis索引缓存配置。
运行环境的SQLite需支持FTS5；建库创建索引，查询和预热不会全量读取正文或补建索引。

```env
REDIS_URL=redis://127.0.0.1:6379/0
REDIS_MAX_CONNECTIONS=20
```

## Knowledge Service

Knowledge 所有配置模型与环境变量投影都集中在
`knowledge/settings.py`。RAG 和建库模块只接收各自的 `RagSettings` 和
`IngestionSettings`，不依赖对方配置。

Agent、MCP 和评测入口必须使用远程模式：

```env
RAG_RUNTIME_MODE=remote
KNOWLEDGE_SERVICE_URL=http://127.0.0.1:8001
KNOWLEDGE_SERVICE_API_KEY=replace-with-a-random-secret
KNOWLEDGE_SERVICE_REQUIRE_API_KEY=true
KNOWLEDGE_SERVICE_TIMEOUT=150
```

`RAG_RUNTIME_MODE=local` 只用于 Knowledge Service 本身和显式离线维护。远程模式缺少
URL 时应直接启动失败，不会静默打开本地 Chroma。

检索和存储参数包括：

- `RAG_DEVICE`
- `RAG_CPU_RERANK_CANDIDATES`
- `RAG_CUDA_RERANK_CANDIDATES`
- `RAG_RERANK_TOP_N`
- `SEMANTIC_CACHE_TTL`
- `SEMANTIC_CACHE_THRESHOLD`
- `CACHE_MIN_SCORE`：逐 Chunk 缓存准入分数下限，默认 0.5，仅筛选本次原始 Top-K
- `RAG_MAX_CONTENT_CHARS`：检索响应中每个 Chunk 的正文截取长度，默认 800 字符，超出另加省略标记
- `CHROMA_DB_PATH`
- `CHUNK_STORE_PATH`

`RAG_RERANK_TOP_N` 是服务内部重排保留数，不是 Agent 返回数；Agent 工具目前固定请求
Top-3。缓存只写入其中分数合格的项，命中可以少于 3，不会补检索。按 ID 读取返回完整正文；
邻居只在临时模型输入中追加，仍受总输入预算约束，不受入 State 的工具限幅二次处理。

`KNOWLEDGE_SERVICE_TIMEOUT` 默认 150 秒，同时用于 Knowledge HTTP 客户端和 Agent RAG
工具等待预算；它不是仅重排阶段的超时。RAG 适配器不自动重试超时，`TOOL_TIMEOUT`
表示调用方终止等待，不保证服务端或线程中的计算已经结束。详见[部署排障](deployment.md)。

## Docling 与离线模型

```env
DOCLING_ENABLED=false
DOCLING_PARSER_MODE=auto
DOCLING_BASE_URL=http://127.0.0.1:5001
DOCLING_MAX_PDF_PAGES=200
DOCLING_CHUNKING_MAX_TOKENS=448
DOCLING_CHUNKING_TOKENIZER=BAAI/bge-small-zh-v1.5

HF_HUB_OFFLINE=true
TRANSFORMERS_OFFLINE=true
```

`auto`模式结合文档画像初选Local/Docling；Local质量不合格时，启用的Docling仍可整篇接管。
`DOCLING_CHUNKING_MAX_TOKENS`和`DOCLING_CHUNKING_TOKENIZER`保留现有配置名，
只在统一`DocumentProcessor`中控制两种PDF解析器产物的检索表示，默认448 Token，包含特殊Token。
Tokenizer默认与`EMBEDDING_MODEL`对齐；显式设置时需保持一致，其他文件格式不受影响。
原始父表完整保存，索引生成表级入口及限长行组，不再使用上游Chunk接口或重新合并长Chunk。
`KNOWLEDGE_SERVICE_INGESTION_ROOT`也是源PDF引用根目录。`ParsedDocument.source_pdf`保存相对路径、
SHA256、字节数和离线回退根目录；服务运行时优先使用配置根目录。`INGESTION_EVIDENCE_STORE_PATH`
只保存结构化文档、原生JSON、图片及质量审计，不复制源PDF。移动语料时保持相对路径并修改根目录配置。
旧`DOCLING_CHUNKING_MERGE_PEERS`、`DOCLING_PRESERVE_TABLES`已移除，应从本地部署配置中移除。
`DOCLING_STRICT_MODE`仅控制服务就绪预检，不能放宽质量准入或允许失败Local回填。
这些参数只影响之后的解析任务，已有文档需要重新入库才会生效。完整阈值以
[.env.example](../.env.example) 为准。
