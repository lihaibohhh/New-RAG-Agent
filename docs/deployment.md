# 运行与部署指南

本文覆盖 Docker、本地进程、Knowledge Service、Docling 和 MCP 的启动方式。

## 前置条件

- Python 3.10+
- Conda 环境 `new_agent`
- Docker Desktop 与 Docker Compose（容器部署）
- 可选 PostgreSQL
- Redis
- 已准备的模型缓存和私有文档目录

安装依赖：

```powershell
conda run -n new_agent python -m pip install -e . --group dev
```

复制并填写环境变量：

```powershell
Copy-Item .env.example .env
```

## Docker Compose

```powershell
docker compose config --quiet
docker compose build knowledge-service agent-app agent-web
docker compose up -d redis knowledge-service agent-api agent-web
docker compose ps
```

以上命令启动 React 前端、FastAPI、Redis 和单 Worker Knowledge Service。
`agent-api` 与 `agent-app`、`knowledge-service` 使用 `new-react-agent-app:cuda` 镜像，
分别启动 API、Streamlit 和知识服务。默认 Compose 请求 GPU，主机须配置可用的 NVIDIA 容器运行环境。
需要 Streamlit 时另执行 `docker compose up -d agent-app`。Knowledge Service 是 Chroma、
BM25、Embedding、Reranker 和 Chunk Store 的唯一在线所有者。

启动容器前，应停止其他直接打开相同 Chroma 目录的进程或容器，避免 HNSW 多进程争用。

默认地址：

| 服务 | 地址 |
|---|---|
| React 演示前端 | `http://127.0.0.1:3000` |
| Streamlit（可选） | `http://127.0.0.1:8501` |
| FastAPI（Compose） | `http://127.0.0.1:8010` |
| Swagger（Compose） | `http://127.0.0.1:8010/docs` |
| Knowledge Service | `http://127.0.0.1:8001` |

本地 Python 启动示例使用 FastAPI 8000 端口，与容器映射的 8010 不同。

## 健康检查

```powershell
curl.exe http://127.0.0.1:8001/api/v1/health/live
curl.exe http://127.0.0.1:8001/api/v1/health/ready
```

`live` 只确认 HTTP 进程存活；`ready` 会检查真实知识库资源，因此能够发现 Chroma、
Chunk Store 或预热失败。

Knowledge 的 readiness 在未就绪或资源检查失败时返回 HTTP 503，成功时返回200；
Compose 对 Knowledge 的健康检查使用 liveness，容器显示 healthy 不代表已具备检索能力。
Agent API 的 readiness 单独检查应用及 Checkpointer，不应与 Knowledge readiness 混为一谈。

首次使用需通过正式建库生成SQLite正文与FTS5索引、Chroma向量索引；不提供库迁移或兼容模式。
SQLite运行库需启用FTS5（使用标准contentless表，不要求新版contentless-delete功能）。
启动、预热和读取接口仅使用已建立的索引，不扫描全文或补建索引。
`building`、`incomplete`或未初始化的Chunk库会使查询返回503。中途失败后使用同一个语料目录重试；
已全部写入并记录哈希的文件跳过，未完成文件重新解析并按稳定Chunk ID更新。
若数据及清单已完成而最终状态未提交，再次建库核对同目录文件指纹后会补完状态并失效缓存。
代码部署不会修改现存数据，完整建库由操作者指定准确目标后执行。

源PDF直接引用语料挂载内的文件，`KNOWLEDGE_SERVICE_INGESTION_ROOT`同时作为源文件解析根目录。
`evidence`不再保存源PDF副本；语料挂载必须持续可读。迁移需连同源语料、证据、两库及哈希清单一起复制，
并在目标机器配置新的根目录、保持内部相对路径。回查PDF时大小或SHA256不符会报错，需重新解析相应文件。
预热状态可通过受鉴权保护的接口查看：

```powershell
curl.exe http://127.0.0.1:8001/api/v1/runtime/warmup `
  -H "X-Knowledge-Service-Key: <your-key>"
```

## 模型缓存

Knowledge Service 默认使用离线模型缓存：

```env
HF_HUB_OFFLINE=true
TRANSFORMERS_OFFLINE=true
```

首次部署且缓存为空时，可以临时设为 `false` 完成模型下载。确认缓存完整后恢复离线
模式，降低服务重启时受外部网络影响的概率。

如需指定 Python 包镜像：

```powershell
docker compose build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple knowledge-service agent-app
```

## PostgreSQL 与 Redis

Agent 在容器中而 PostgreSQL 位于 Windows 宿主机时，使用：

```env
POSTGRES_DOCKER_DB_URL=postgresql://user:password@host.docker.internal:5432/finance_agent
```

Redis 不保存 Agent 会话，也不承担向量检索。它用于语义缓存、API 限流
和每日 Token 预算。不要把 Redis 端口直接暴露到公网。
Compose 默认关闭 Redis 的 RDB/AOF 持久化；容器重启后不应依赖缓存仍然存在。
仅设置 PostgreSQL 连接串不会自动切换后端，需同时设置 `CHECKPOINT_BACKEND=postgres`。

## Docling 离线解析

Docling 只参与解析和建库，不参与日常在线查询。

默认 `ingestion` profile 已统一使用建库模块的完整修复转换。模型继续运行在原有
`docling` 容器，HTTP 入口为 `knowledge.server:create_docling_app`；转换、修复和任务管理
均归 `knowledge/ingestion/`。不存在另一份修复服务部署，容器地址和端口保持 `docling:5001`。
代码更新后需重新创建该容器才会使用新入口；此操作不会自动重建已有知识索引。
若设置 `DOCLING_API_KEY`，本机调用 `/ready` 时也需提供对应的 `X-Api-Key` 请求头。

```env
DOCLING_ENABLED=true
DOCLING_PARSER_MODE=auto
DOCLING_BASE_URL=http://127.0.0.1:5001
DOCLING_CHUNKING_MAX_TOKENS=448
DOCLING_CHUNKING_TOKENIZER=BAAI/bge-small-zh-v1.5
INGESTION_EVIDENCE_STORE_PATH=./data/knowledge/evidence
```

正式PDF路径请求原生结构，再由统一处理包生成受Token预算约束的检索单元，完整表格和图像资产独立保存。
上述Token参数只由统一处理层消费，适用于Local与Docling；旧分块接口及其MERGE_PEERS/PRESERVE_TABLES配置已移除。
Compose将证据固定到`/app/data/knowledge/evidence`，已有`./data/knowledge`挂载会持久化它。
正式结构化路径质量失败不会因`DOCLING_STRICT_MODE=false`而回填Local；关闭Docling时不合格Local文件将隔离。
`DOCLING_PARSER_MODE=local`表示先Local，启用Docling后仍可整篇质量接管。批次是否因隔离文件停止由`RAG_INGESTION_FAIL_FAST`控制。
候选快照和准入报告保存在证据目录的assets/quality中，未通过文件不产生成功哈希记录。
切换代码不会自动重处理未变文件；统一重建需配套新的证据目录、Chunk库、向量库和哈希清单，具体边界见
[建库模块](../knowledge/ingestion/README.md)。

启动服务：

```powershell
docker compose --profile ingestion up -d docling
docker compose --profile ingestion ps
curl.exe http://127.0.0.1:5001/ready
```

由 Knowledge Service 发起增量建库。路径必须相对于
`KNOWLEDGE_SERVICE_INGESTION_ROOT`：

```powershell
curl.exe -X POST http://127.0.0.1:8001/api/v1/ingestions `
  -H "Content-Type: application/json" `
  -H "X-Knowledge-Service-Key: <your-key>" `
  -d '{"relative_path":"."}'
```

在另一个终端查看基础进度（日志由 Knowledge Service 汇总输出）：

```powershell
docker compose logs -f --tail 100 knowledge-service
```

日志包含扫描与待处理文件数、每份文档解析开始/完成、Docling 分段开始/完成、
每批向量生成与写入阶段，以及最终成功/失败/空文档数量。
`解析进度 N/M` 统计已返回解析结果的文档（含失败和空结果），不代表入库已完成；
以批次写入及建库流程结束日志判断写入状态。单个 Docling 子任务运行期间不会伪造百分比。
使用 `docker-compose.dev.yml` 开发覆盖配置时，`./knowledge` 已挂载到容器且启用
Uvicorn `--reload`，挂载范围内的 Python 修改通常无需重建镜像。需要手动重载时可执行：

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml restart knowledge-service
```

仅使用基础 `docker-compose.yml` 时没有源码挂载，更新代码需要重新构建镜像；
依赖、Dockerfile 或系统库变化也需要重新构建镜像。

改变容器环境变量或 `.env` 后需要重新创建对应服务，单纯 `restart` 不会更新已有容器环境。
重新创建知识库服务前应确认没有正在执行的建库或查询任务。

### Windows删除知识库目录后的挂载恢复

Compose实际使用宿主机 `./chroma_db`，不是 `./chroma`；SQLite和证据目录位于
`./data/knowledge`。在容器运行期间删除挂载目录，运行中的进程和挂载可能仍指向旧目录。
先区分 `No such file or directory`（Errno 2）和 `Permission denied`（Errno 13），
不要把目录消失直接当作访问权限问题。

确认任务已停止后，以下命令补齐目录并重新建立挂载，不删除已有文件，也不会启动建库：

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml stop knowledge-service
New-Item -ItemType Directory -Force -Path ./chroma_db, ./data/knowledge, ./data/knowledge/evidence | Out-Null
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --no-deps --force-recreate --no-build knowledge-service
```

仅使用基础配置部署时，去掉两个命令中的 `-f docker-compose.dev.yml`。恢复后应以
服务实际用户 `app`（UID/GID 10001）验证新建子目录、文件写入及替换，SQLite还需要能创建
WAL/SHM等侧文件；仅修改数据库主文件的权限不够。Windows挂载应检查宿主机ACL及继承，
Linux宿主机则检查目录属主和运行用户是否匹配；只在确认Errno 13和具体目标后定向修复。

2026-12-17本地恢复中，缺失 `chroma_db` 的旧挂载返回Errno 2，已有 `data/knowledge` 可写。
补回目录并重建Knowledge服务容器后，三个目录均通过app用户的新建两级子目录、读写、
文件替换及临时SQLite WAL提交检查，无需修改ACL或改用root运行服务。探针文件已清理。
空库的存活检查可正常通过，但就绪检查仍可能返回503；需以返回的空库/未初始化状态判断，
不能把它直接解释为权限失败。重新建库仍需显式发起请求。

`auto` 模式会根据扫描特征、图片比例、表格、多栏布局和本地解析质量选择解析器。
Local/Docling均返回原始结构，统一处理层对正文、表级、行组和图片文字入口实施默认448 Token预算；完整父表独立保存，超长不可拆行保留原文并记录未索引诊断。
Docling 与 Knowledge Service 共用 `data/model_cache`，首次使用新 Tokenizer 时下载一次，
后续容器重建继续复用。超过 `DOCLING_MAX_PDF_PAGES` 的文档会在解析前拒绝。

完成建库后可停止：

```powershell
docker compose --profile ingestion stop docling
```

## 本地进程

本地 Agent/MCP 仍通过 HTTP 连接 Knowledge Service。需要本地运行 Knowledge 时可执行：

```powershell
conda run -n new_agent python -m uvicorn knowledge.server:app --host 127.0.0.1 --port 8001
```

不要与容器同时打开同一知识库存储目录。

Streamlit：

```powershell
conda run -n new_agent python -m streamlit run scripts/streamlit_app.py
```

FastAPI：

```powershell
conda run -n new_agent python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

MCP stdio：

```powershell
conda run -n new_agent python mcp_rag_server.py
```

安装项目后也可以直接运行 `financial-rag-mcp`。

## MCP 客户端接入

Inspector：

```powershell
npx -y @modelcontextprotocol/inspector -- conda run -n new_agent python mcp_rag_server.py
```

注册到 Codex：

```powershell
codex mcp add financial-rag --env MCP_EXPOSE_ADMIN_TOOLS=0 -- financial-rag-mcp
```

默认只需调用 `query_financial_reports`。诊断场景可以设置：

```env
MCP_EXPOSE_ADMIN_TOOLS=true
```

然后使用知识库检查和预热状态工具。MCP stdout 只能写协议消息；通过
`MCP_LOG_PATH` 指定日志文件，写入失败时会降级到 stderr。

## 检索超时与日志定位

`TOOL_TIMEOUT` 表示 RAG 工具超过 `KNOWLEDGE_SERVICE_TIMEOUT`（默认 150 秒）停止等待，
不等于知识库未命中，也不保证服务端同步线程已停止。当前 RAG 工具不自动重试超时；
Agent 之后可能再提出其他查询，应与工具适配器的自动重试区分。

默认 `RAG_MAX_PARALLEL=1`，同一批多个 RAG 会分波次串行执行。当前 Compose 设置
`RAG_DEVICE=cuda`、重排微批大小 8、推理并发 1；候选数取决于设备档位与配置覆盖。
使用 CPU 配置时，重排耗时可能远大于召回；不要把历史 CPU 耗时当作当前 GPU 部署的性能基线。
邻居读取在检索返回之后，不能把 RAG 工具的 150 秒超时直接归因于邻居补齐。

```powershell
docker compose logs --since 15m --tail 200 knowledge-service agent-api
docker stats --no-stream
```

结合工具结果 `meta.timings` 区分 `cache_get`、`bm25`、`vector`、`rerank` 等阶段。
在应用日志允许 INFO 时，还可查看 `Reranker scored` 的 `queue_wait` 和 `inference`；
仅有 Uvicorn 访问日志并不能证明这些阶段已被记录。超时返回可能没有完整 timings，
此时不能仅凭截图确定瓶颈，也不宜直接扩大超时作为性能修复。

上下文检查应查看工具之后的真实 LLM 子调用 Input，而非仅查看 RAG 工具的 query Input
或原始 Output。LangSmith 如启用会记录实际送入模型的临时邻居；“Checkpoint 不保存邻居”
并不意味着追踪系统不记录其正文。上下文级别与真实用量也可检查
`last_context_diagnostics`。完整验收步骤见[评测指南](evaluation.md)。

## 公网部署检查

- 使用 HTTPS 和反向代理。
- 设置随机长 API Key 和 Knowledge Service Key。
- 不公开 Redis、PostgreSQL、Chroma 或 Docling 端口。
- 限制 Knowledge Service 建库根目录。
- 监控 readiness、请求失败率、TTFT、Token 和成本。
- 使用单 Worker Knowledge Service，避免本地索引的多写者问题。
