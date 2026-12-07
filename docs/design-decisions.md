# 关键设计取舍

本文记录影响系统可靠性、可维护性和研究质量的关键取舍。

## 可信证据型研究，而非通用聊天

系统提示词和行业研究 Skill 要求：

- 优先使用私有研报和公开一手来源。
- 标明信息截止日期与来源日期。
- 区分历史事实、机构预测、预测修订和模型判断。
- 核对单位、币种、地域、财年/自然年和产品规格。
- 对关键数值和 CAGR 进行复算。
- 不把相关性包装成确定因果。
- 在交付前检查引用、矛盾、缺失信息和风险。

Skill 在当前用户轮内确定性选择并瞬态注入，不跨轮隐式继承。这样能够保持运行时简单，
同时要求用户在需要研究报告时于同一轮明确任务和交付格式。

## PDF 解析

金融研报常见双栏、表格、页眉页脚和扫描页。单纯按字符提取容易造成阅读顺序错乱、
表格断裂和页码丢失。

当前方案：

- 普通文字型 PDF 使用 PyMuPDF 读取带坐标文本块并恢复阅读顺序。
- 表格使用 pdfplumber 或 Docling 原生单元格，先保存行列/跨度和资产，再生成受Token预算约束的检索入口。
- 复杂、扫描、图像密集或本地解析质量不足的 PDF 路由到 Docling。
- 正式结构化路径增加分级准入：Local按页优先核验表格，需要重试时可提前停止并由Docling整篇接管；Docling整体失败不回填Local。最终文档级错误拒绝整篇，局部缺陷隔离相关块，未确认关系带提示入库。
- 旧Local/Docling直接分块接口和旧Router回退分支已移除；新Local独立拥有排序与区域重叠算法，Docling保留原生转换、分页、轮询及重试。
- PDF解析器先交付`ParsedDocument`及文本/表格/图片块，经统一处理包桥接`ParseResult` / `ParsedChunk`契约；非PDF沿用原路径。

正文默认按 Token 上限分块，该上限不承诺每块都达到目标长度；页边界、表格和段落结构
可能产生短块。相邻正文扩展用于补足上下文，但不合并 Chunk 的来源页码或原文身份。
结构化本地入口保留短文字和嵌入图片，但仍不能保证正确识别矢量统计图和表头；Docling原生结果也可能缺失语义标签。
Local/Docling目录规则统一在`document_processing/navigation.py`：明确标题与至少3条短目录条目共同确认，目录默认0检索单元，原始证据保留。
Local在表格检测前判别，Docling在原生适配时判别；纯目录输入通过完整性门槛后主动跳过并记录哈希，失败与普通空结果仍保持隔离。
目录页所附说明初期也不入事实索引；无标题续页和缺OCR的扫描目录不保证识别。规则、验证证据和取舍见处理包README“Local与Docling共享目录规则”。
新检索单元按原始Block关系生成version2正文邻接，保留图片/目录/章节边界；同页直接相邻的完整短表可在模型输入中临时补充。
2026-12-07用户收敛首版范围：自动补表只接纳含来源≤1200字符的完整表，每次结果最多2张；超限/部分表跳过，直接表格命中不自动扩展父表。原始证据、行组索引和显式读表接口继续保留。
指定文档/页码访问归于后续工具/检索能力，本阶段不研究或作为阻塞；单位/期间/标题等复杂语义关联先保留契约和引用框架，后续升级时统一重建。原评估失败不删改，也不再据这些延期项追加本阶段测试。

代价是建库链路更复杂，但可以把 OCR 和在线检索资源隔离。

### PDF 建库实验入口（供 Codex 继续工作）

原始证据与检索单元框架已迁入建库独立包
[`knowledge/ingestion/document_processing/`](../knowledge/ingestion/document_processing/README.md)。
输入`ParsedDocument`包含`TextBlock/TableBlock/FigureBlock`，处理后生成`RetrievalUnit`，
并可桥接现有`ParsedChunk`契约；提供显式目录的文档JSON与资产保存/读取。
对应测试为[`tests/test_pdf_raw_evidence.py`](../tests/test_pdf_raw_evidence.py)和
[`tests/test_document_processing.py`](../tests/test_document_processing.py)。
按用户要求统一重新建库；图表上下文仅以`RelatedContext.text_ids/title_ids`关联已有文本和标题。
Local/Docling现已提供显式`parse_document(request, store=...)`结构化入口：前者在Markdown前保存单元格、坐标及图片，
后者使用原生JSON转换接口。PDF路由、Runtime及正式建库入口现已接入统一处理包；原适配器`parse()`仅保留直接调用兼容，正式知识库未重建。
未增加远程视觉模型调用或跨页关系推断，结构化适配测试见
[`tests/test_structured_pdf_adapters.py`](../tests/test_structured_pdf_adapters.py)。
此前[`raw_evidence.py`](../experiments/pdf_ingestion/raw_evidence.py)是历史原型，不再作为新实现入口。

继续研究或改造 PDF 解析、表格分块、目录识别、图片保留及检索返回时，先进入
[`experiments/pdf_ingestion/`](../experiments/pdf_ingestion/)，优先阅读
[`BACKEND_COMPARISON.md`](../experiments/pdf_ingestion/BACKEND_COMPARISON.md) 的三路线选型范围、运行证据位置与服务恢复说明；
此前模型验证见
[`SEMANTIC_RESULTS.md`](../experiments/pdf_ingestion/SEMANTIC_RESULTS.md) 与
[`SEMANTIC_METHOD.md`](../experiments/pdf_ingestion/SEMANTIC_METHOD.md)，核对真实模型理解、检索交付及实验设计修正；
总体解析建库的独立报告结果、回退和正式接入边界见
[`INDEPENDENT_RESULTS.md`](../experiments/pdf_ingestion/INDEPENDENT_RESULTS.md)，
冻结协议、标注勘误与限制见 [`INDEPENDENT_METHOD.md`](../experiments/pdf_ingestion/INDEPENDENT_METHOD.md)。
历史证据见 [`FINDINGS.md`](../experiments/pdf_ingestion/FINDINGS.md)、
[`HOLDOUT_RESULTS.md`](../experiments/pdf_ingestion/HOLDOUT_RESULTS.md) 和
[`TARGETED_RESULTS.md`](../experiments/pdf_ingestion/TARGETED_RESULTS.md)；脚本使用说明见实验目录的
[`README.md`](../experiments/pdf_ingestion/README.md)。按最新报告的路径定位完整证据包，核对原始记录后再作判断。

截至 2026-12-06，四步方案的简化版已在代码中接线；相关离线回归194项通过。
配置/重建注意事项及待实现边界见处理包README的“正式编排接线”章节。
正在运行的正式容器未重新部署，正式数据库未重建。
后续闭环已增加受鉴权表格读取接口、Block级邻接及临时模型输入补充，向量/BM25排序算法未调整；最终相关离线回归307项通过，部署状态仍未变化。
真实模型已验证单值读取和主动续读，同时暴露完整材料下全页计数仍错误。最新结果与失败证据以处理包README“闭环验证”记录为准，不将工程贯通表述为语义验收通过。
质量路由后续完成：相关回归324项通过，真实两页评级PDF验证了Local第1页早停、Docling整篇接管及35个最终条目均来自Docling；证据见处理包README“PDF质量路由与入库门槛”。正式库和部署状态未改变。
共享目录规则后续完成：新增27项目录用例，相关回归合计351项通过；9份冻结页包13页验证了汽车/SPD目录零索引、其余7份页包未被目录规则排除。Local为新解析、Docling为缓存重放，完整证据位置和限制见处理包README“Local与Docling共享目录规则”。正式库和部署状态仍未改变。
2026-12-07端到端对照见[真实效果评估](ingestion-evaluation-2026-12-07.md)：60次真实模型调用完整，评级题新旧均5/8，其他报告数值题9/11→6/11；当前不建议直接全量重建替换。
评估当时提出修复整篇质量拒绝的损失、单位/期间/原页关联、重复补表与字段—值交付；后续用户已将范围访问及复杂语义增强延期。主对照Docling使用缓存原生结果，不称新一轮在线转换。
后续已完成质量分层：文档级故障拒绝整篇，块级明确缺陷只隔离相关块，表头/关系未确认带提示入库且禁止自动补表。Local仍可触发整篇Docling重试，早停部分候选不能回填。审计和批次报告区分部分可用，原文及资产保留。
相关离线回归366项通过；9份页包13页原生缓存回放恢复租赁27个入口、4张父表，其中2张未确认。BM25可召回21.1，尚未据此重测模型准确率；原失败分数保留，证据见处理包README“PDF质量路由与入库门槛”。
随后完成[简化初版最终验收](ingestion-final-acceptance-2026-12-07.md)：新增5份报告，共11份原报告的18页、102次真实模型调用。26题旧21/26→新25/26，短表扩展未额外提高正确题数、输入增加约15.2%；续表216.6仍漏召回。371项离线回归通过，支持冻结简化框架与预算。正式库未重建；下一位Codex先读该报告的`final_scope.json`/`final_report.json`入口，历史分数与延期项不删改。
该轮按用户新授权停止原四个容器并关闭Docker Desktop以释放内存，卷和正式数据库保留，未自动恢复；此前“服务运行”的记录属于前轮状态。
历史实验配方存在已记录的回退，不能直接整体替换正式实现。实验目录被 Git 忽略，完整证据包位于本机系统临时目录，
并非永久归档；若入口或证据已缺失，明确说明缺失范围，不把文档摘要当作已复核的原始证据。

## 混合召回与精排

BM25 擅长行业名称、政策术语、指标和产品型号等精确匹配；向量检索擅长语义近似。
系统并行执行两路召回，使用 RRF 融合去重，再由 Cross-Encoder 精排。

```text
BM25 Top-K ─┐
             ├→ RRF → Filter → Reranker → Top-N
Vector Top-K ┘
```

Reranker 候选数量按设备档位限制，以控制 CPU 推理负担，但不保证满足固定响应时延。最终是否提高候选数，应以
Recall、MRR、nDCG 和 P95 延迟的联合评测为依据。

## 语义缓存

写入前先截取本次请求的原始 Top-K，再按每个 Chunk 自身的重排分数筛选。
`top_score` 仅为诊断信息，不能替代其他 Chunk 的分数或授权整批写入。

| 原始 Top-K 中的 Chunk | 策略 |
|---|---|
| 自身有限重排分数 `>= CACHE_MIN_SCORE`（默认 0.5） | 缓存该 Chunk |
| 分数缺失、非有限值或低于门槛 | 不缓存该 Chunk；其他合格项仍可缓存 |
| 非空 Top-K 全部不合格 | 跳过写入，不伪装成空结果 |
| 传给缓存的列表本身为空 | 仅精确缓存，短 TTL 为 300 秒 |

重排分数是模型输出的准入信号，不是经过校准的真实性概率。它不能替代引用核验。
缓存可返回少于 K 条，命中时不为凑数补检索。不同查询独立使用精确键和语义项，可以跨多轮
RAG 共存，不按对话轮次清空；重复查询更新同一项，受 TTL、语义索引容量和 Redis 容量约束。
临时邻居与 Top-K 外的额外重排候选都不进入查询缓存。

当前命名空间为 `rag:v3:*`，用于隔离旧的整批最高分准入策略；旧键保留到原 TTL 到期。
缓存准入门槛（`CACHE_MIN_SCORE`）、语义匹配门槛（`SEMANTIC_CACHE_THRESHOLD`）以及
检索重排过滤门槛属于不同环节，不能混用。

缓存不是证据来源。最终报告仍应引用原始文件或公开页面。

检索结果和工具 `meta` 携带三个缓存专属诊断字段。只有命中时，
`cache_tier` 为 `exact` 或 `semantic`，`matched_query_id` 为命中查询的
SHA-256 摘要。语义查找的 `best_similarity` 是本次有效候选的最高余弦相似度，
低于阈值或对应结果已失效时也保留该分数。精确命中、跳过缓存、没有有效候选
或无法计算时，该值为 `null`。这些值描述读取时的状态，后续写入缓存不会修改它们。
旧版 HTTP 响应缺少这些字段时按 `null` 解码。工具输出预算紧张时可省略这些诊断，
优先保留证据正文和来源位置。

## 工具调用协议

模型可能把格式不合法的复杂工具参数放入 `.invalid_tool_calls`。如果路由只检查
`.tool_calls`，就会误判为“没有工具调用”，并可能把悬空调用写入 Checkpoint，导致
下一轮恢复后出现 Provider 400 错误。

因此协议检测统一覆盖有效与无效 tool call，并在三个位置执行：

1. 路由判断；
2. 模型输入前的消息修复；
3. 预算或异常退出时的 ToolMessage 闭合。

协议完整性优先于继续尝试工具。

## 分离业务预算与图熔断

`MAX_MODEL_ROUNDS`、`MAX_TOOL_BATCHES`、`MAX_TOOL_RETRIES`、
`RAG_CALL_LIMIT`、`SEARCH_CALL_LIMIT` 和 `TOTAL_TOOL_CALL_LIMIT`
表达业务预算；`RECURSION_LIMIT` 只防止图异常循环。

剩余步骤判断拆成多个函数，是因为它们位于不同生命周期位置：

- 模型调用前，需要为工具、结果处理和最终总结预留步骤。
- 工具节点入口，需要再次确认工具执行后仍能安全收口。
- 工具处理后，需要判断继续循环还是立即总结。
- 调度最终节点前，需要确认还容得下独立总结步骤。

这些函数共享同一设计目标，但前置状态和所需余量不同。分开命名可以让每个节点表达自己
的局部不变量，也便于针对边界值独立测试。

## RAG 配额与连续未命中

`RAG_CALL_LIMIT` 是当前用户轮的独立 RAG 次数上限；其他工具不会直接扣减它，但会
共享总工具次数、工具批次和图步骤预算。RAG/Search 的软额度允许模型为新的、
非重复查询使用扩展额度；硬额度负责确定性终止。

`CONSECUTIVE_FAILURE_THRESHOLD` 统计连续
`has_relevant_content=False` 的 RAG 结果。达到阈值后继续改写相似查询通常收益很低，
因此 Agent 停止检索、说明证据不足并收口。一次有效 RAG 结果会中断连续未命中序列。

这与工具异常重试不同：执行错误由 `MAX_TOOL_RETRIES` 控制，无相关内容由连续未命中
阈值控制。

## 上下文管理

每次调用先从原始 State 构造临时模型输入。历史用户轮次优先使用派生记忆并按预算执行
L0→L1→L2→L3；派生记忆缺失时才使用旧版历史投影和完整轮次裁剪回退。
当前轮问题、系统约束与工具协议优先保留，必要时缩短索引和工具正文，仍超限则在调用
Provider 前明确失败。详细级别和固定摘录上限见[架构说明](architecture.md)。

这里有两种独立的信息缩减：生成记忆时的固定条数/字符限制，以及调用前的 Token 预算降级。
所以即使所有历史都是 L0，仍可能缺少后一次检索的原文。当前每轮 RAG 先到先得的选择方式
可能让目录挤占正文；历史回答可维持对话，但不能视为新的原始证据。

邻居扩展、同轮跨 RAG 去重都只修改临时副本；缓存、Checkpoint 与历史记忆不保存邻居正文。
这种选择减少持久化重复，代价是后续逐字核验可能需按 ID 再读正文。当前没有历史相关性筛选、
跨历史轮次正文去重或完整的引用回取调度。它们是后续优化方向，不是已经实现的能力。

已识别的低概率边界包括：空正文绕过上游过滤时可使去重函数出现 `KeyError`；上下文预算
裁剪未保留全部 `deduplicated_references` / `retrieval_queries`，且不保证唯一 Anchor 正文
先于邻居保留。正常工具链已有空正文过滤，本地对话抽查未触发本轮预算裁剪，不能据此声称
这些边界已经修复或高频发生。

本地 Token 估算是确定性的近似值，不冒充 Provider 的精确计数。配置真实上下文窗口后，
系统还会预留输出 Token 和安全余量。当前估算以 UTF-8 字节数近似，只向上校准；中文与
JSON 较多的输入可能明显高估。真实用量以 Provider 返回的 `prompt_tokens` 为准。

## Knowledge Service 单写者

Chroma/HNSW、BM25 和 Chunk Store 由单 Worker Knowledge Service 持有。Agent、MCP 和
评测通过 HTTP 客户端访问，不直接加载 Embedding/Reranker，也不打开索引文件。

这样减少多进程争用和缓存失效不一致，代价是增加一个服务边界和网络调用。Transport
Schema 与 Codec 集中维护，避免 Client 和 Server 各自重建领域对象。

## FastAPI 服务护栏

服务层包含：

- API versioning
- request_id 全链路追踪
- problem+json 错误体
- API Key 鉴权
- 匿名 IP 固定窗口限流
- per-user 每日 Token 预算
- token 级 SSE
- 断连取消上游执行
- Prometheus 指标
- FakeAgent/fakeredis 离线回归

流式接口发生错误时仍按协议发送 `error` 和 `done`，让客户端能够稳定关闭状态。

## MCP 生命周期

MCP 启动入口保持轻量，不在 stdio 握手阶段预热 Embedding、Reranker、Chroma 或 Redis。
首次业务查询由 Knowledge Service 按需预热。

普通客户端默认只看到必要工具；健康检查和显式预热属于管理能力，通过环境变量开启。
MCP 应用显式持有远程 Runtime，并在 stdio 退出后释放连接，不依赖模块级服务单例。
