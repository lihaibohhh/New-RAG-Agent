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
| `RAG_CALL_LIMIT` | 当前用户轮内被接受执行的知识搜索调用上限，不含证据读取 |
| `SEARCH_CALL_LIMIT` | 当前用户轮内联网搜索硬上限 |
| `TOTAL_TOOL_CALL_LIMIT` | 当前用户轮内全部工具调用硬上限 |
| `RAG_SOFT_CALL_LIMIT` / `SEARCH_SOFT_CALL_LIMIT` | 普通额度；其后只接受非空且未重复的新查询 |
| `RAG_MAX_PARALLEL` / `SEARCH_MAX_PARALLEL` | 每个执行波次的分能力并发上限 |
| `CONSECUTIVE_FAILURE_THRESHOLD` | RAG 连续返回无有效内容后主动终止的阈值 |
| `RECURSION_LIMIT` | LangGraph 图步骤的最后安全熔断 |
| `MAX_TOOL_OUTPUT_CHARS` | 工具进入 State 前的信封/正文限幅，优先保留协议与来源；极小预算仍需最小错误信封 |
| `ENABLE_NEIGHBOR_CONTEXT` | 默认 `true`；模型输入临时补充可靠的一跳正文及完整短表，可关闭做对照；不关闭同轮原始命中去重 |

工具配额规则：

- 成功、未命中和执行失败的 RAG 调用都会占用一次配额。
- 执行前因配额不足而被拒绝的调用不占用配额。
- 其他工具不占用 `RAG_CALL_LIMIT`，但所有工具都会占用 `TOTAL_TOOL_CALL_LIMIT`。
- `read_internal_evidence` 的目录、读表和读图均不占用 RAG 普通/硬额度，也不计入连续 RAG 未命中；暂不设独立次数上限，仍保留重复调用拦截及全局工具、模型轮次和工具批次上限。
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
同一用户轮次共享最多 6 个正文邻居、2 张短表及 16000 字符的补充额度；每张短表含来源最多
1200 字符，部分表格或长表不自动续读。读取只信任 version 3 的同文档/章节关系，正文要求
反向引用和不超过 1 页的顺序页距。预算投影先保留原始命中；补充不足时省略，不牺牲命中正文。
调整本开关或输入预算不需要重建知识库；更新关系生成规则需要重新写入元数据，旧版引用不会在查询时自动升级。

`KNOWLEDGE_SERVICE_TIMEOUT` 默认 150 秒，同时用于 Knowledge HTTP 客户端和 Agent RAG
工具等待预算；它不是仅重排阶段的超时。RAG 适配器不自动重试超时，`TOOL_TIMEOUT`
表示调用方终止等待，不保证服务端或线程中的计算已经结束。详见[部署排障](deployment.md)。

## Docling 与离线模型

默认 Compose 的 `docling` 进程固定运行建库模块拥有的完整修复转换，地址仍为
`http://docling:5001`（宿主机访问使用下列本机地址）。HTTP 入口复用
`knowledge.server:create_docling_app`，任务、转换、跨行匹配、列校正和图片候选实现均在
`knowledge/ingestion/`。不再配置第二套修复服务、5002 端口或 `DOCLING_REPAIR_*` 开关。
`DOCLING_API_KEY` 同时供转换进程鉴权及建库客户端使用；健康检查也使用该密钥。
转换进程固定版本、串行子进程推理，每次上传最多 50MiB、每个页段最多 50 页，任务最长
3600 秒，最多 4 个活动/等待任务。`baseline` 只由验证脚本显式选择，不是生产回退路径。
转换子进程默认 `DOCLING_INFERENCE_COMPILE_TORCH_MODELS=false`，直接运行相同模型，
避免短页段反复承担 Torch 编译路径的开销；不关闭 OCR、表格结构、标题层级或图表修复。
需要对照编译执行时可显式设为 `true`；这是转换服务进程配置，修改后需重建其容器配置。
图片拆分关联失败时，同一任务最多从原 PDF 重做一次，仅禁用自定义父子候选筛选，继续执行表格修复；
这不等于切换到 `baseline` 或 Local。原有页段提交重试是另一层有界重试。无需新增环境开关；
修复审计的 `picture_fallback` 及解析诊断说明该页段已采用原生图块，恢复过程仍受任务总时限约束。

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

## 可选图片视觉增强

该配置属于 Knowledge 建库服务，独立于 Agent 对话模型及其密钥。默认关闭；开启后将选中图块的上下文阅读视图及关联原文发往指定模型，产生模型调用成本。每篇文档按现有顺序最多尝试 6 张图，失败也计数，逐图顺序执行，不自动重试。

```env
INGESTION_VISION_ENABLED=false
INGESTION_VISION_BASE_URL=https://api.deepseek.com
INGESTION_VISION_MODEL=deepseek-flash
INGESTION_VISION_API_KEY=
INGESTION_VISION_TIMEOUT=60
INGESTION_VISION_MAX_TOKENS=1024
INGESTION_VISION_MAX_FIGURES=6
INGESTION_VISION_THINKING_MODE=disabled
```

接口须支持带 `image_url` 的 Chat Completions、JSON 对象输出和完整结束标记。`BASE_URL` 填接口前缀，不包含 `/chat/completions`。本地视觉服务可填 `http://127.0.0.1:8001/v1` 及其模型名；容器内访问宿主机时改用实际可达地址。

`THINKING_MODE=disabled`发送DeepSeek的`thinking`参数，适合短摘要预算；其他不支持此扩展的服务使用`provider_default`，请求中不会携带该扩展。代码默认保留供应商行为，因此使用DeepSeek时建议显式设置上面的关闭配置。

仅处理有图像资产、未隔离且非目录/页眉页脚的图片。原图和 OCR 保留，生成解释单独保存，检索文本逐片标注模型来源；标识或装饰分类不生成图片检索入口。失败、截断和不合法 JSON 回退原有 OCR/关联文本，并在解析 warnings 中记录；没有 OCR 的失败图片仍可能没有检索入口。每个资产限制 8MiB，目前支持 PNG/JPEG/WebP。更换模型或配置只影响新解析，现有索引不会自动更新。完整结果与边界见[验证记录](figure-vision-validation-2026-12-14.md)。

图文关联独立于视觉API开关：正式组装在质检后、视觉增强前补充保守的同页关联，并从校验指纹的原PDF生成阅读视图。原生引用优先，版面关联保留文字ID、关系和依据，标记为待核验。单独页脚来源仅经明确来源标记识别后进入图块上下文，不恢复其独立索引。远处来源只传文字，不据此截取整页；两栏同排子图有独立标题时可依据标题分界调整阅读范围，原始裁图仍保留。详见[图文关联验证](figure-context-validation-2026-12-14.md)。

## Agent按问题读取图表

`read_internal_evidence`通过Knowledge HTTP端口读取已命中页内的图表，支持目录、目标数据行及原图核验。目录和目标行默认可用；在线读图与`INGESTION_VISION_*`建库摘要开关分开：

```text
FIGURE_READER_ENABLED=false
FIGURE_READER_MODE=main_model
FIGURE_READER_BASE_URL=https://api.deepseek.com
FIGURE_READER_MODEL=deepseek-flash
FIGURE_READER_API_KEY=
FIGURE_READER_TIMEOUT=60
FIGURE_READER_MAX_TOKENS=1200
FIGURE_READER_THINKING_MODE=disabled
```

设置`FIGURE_READER_ENABLED=true`后，默认`main_model`模式只在工具结果中返回定位引用，再由模型调用边界回取原图，使用主模型及其密钥，无需填写独立`FIGURE_READER_API_KEY`。主模型须支持图像输入和工具调用。会话仅保存引用；历史图需根据目录显式重新选择，不自动展开。图片字节在单次调用中使用，主模型及最终回答阶段均支持；引用和关联文字仍计入文本预算，图片暂不精算Token，也不设固定张数配额，保留Knowledge单图大小限制。模型真实用量正常累计，图文混合调用不用于校准纯文本Token估算。

设置`FIGURE_READER_MODE=reader`可恢复独立视觉读取器，此时需要对应服务密钥，不自动复用其他API密钥。本地兼容服务可更换地址/模型并设置`THINKING_MODE=provider_default`。证据读取不占用RAG搜索额度，暂不设独立次数上限，仍占用总工具预算；独立视觉用量保留在工具`meta.vision`，未并入主模型汇总。主模型模式沿用主模型自身的请求重试设置，不增加独立视觉调用。配置变更需重建Agent应用容器，不需重建知识库。真实验收与边界见[主模型读图](main-model-images-2026-12-18.md)，旧独立模式见[图表读取闭环](evidence-reading-loop-2026-12-14.md)。

在线读图统一在根目录 `.env` 中配置 `FIGURE_READER_ENABLED` 和 `FIGURE_READER_MODE`，无需额外视觉 Compose 文件。启用主模型读图时显式设置为 `true` 和 `main_model`；实际启用状态取决于运行环境，修改后用原基础／开发 Compose 重新创建 Agent 服务。此开关不会改变 Knowledge 服务的 `INGESTION_VISION_*` 建库增强配置。
