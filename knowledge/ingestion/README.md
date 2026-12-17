# 建库模块

正式建库入口为 `runtime.py` 组装的 `LocalIngestionService`。所有转换与修复实现由本模块拥有，验证脚本复用同一实现，不承担生产功能。

图片Embedding与在线精排共用 `knowledge.foundation.retrieval_text`：有独立图题时精简重复图题、来源和共享章节包装行，
完整正文及坐标仍保存于原证据；无独立图题则保留上下文主题。文本和表格不变。
版本管理暂不调整，旧向量不自动刷新，接入及12图回归结果见[说明](../../docs/image-retrieval-text-integration-2026-12-17.md)。

图片默认采用 `INGESTION_IMAGE_STORAGE=deferred`：原图与上下文视图保存为 `PdfCropRef`，
绑定源PDF的相对路径、SHA256、大小、原始物理页码和可见页面归一化坐标，不生成PNG文件。
质检仍验证源PDF与结构化证据、坐标和来源绑定，不为检查引用而渲染图片。
视觉增强启用时只为实际调用的图块临时渲染到内存，模型解释及其输入引用继续保留。
视觉输出Schema失败默认最多追加一次修复调用（`INGESTION_VISION_SCHEMA_RETRIES=1`），
非法与合法响应分别保留审计；HTTP/超时错误不因此重试。每篇默认6个图块，最多12次模型调用。
图片筛选采用 `document_processing/figure_policy.py` 中的 `figure-selection-v2`，无需额外模型：

- 结构化解析取得坐标和原文后、图文关联和视觉调用前，抑制明确的Logo/二维码及至少3页重复的边缘小图；
  邻近业务题注会阻止硬过滤。过滤只影响图片检索入口、同页图片目录和视觉候选，原文、坐标及源PDF仍保留。
- 原PDF可用时，从原生图片对象提取指纹，识别至少3页重复的边缘标识，不要求OCR一致；
  对少字的小型独立矢量图元提取路径线索，单路径圆形/斜边多边形或至少3页重复图元才进入过滤判断。
  图中及紧邻的原生文字、关联业务原文和题注提供保护；独立矩形可能是统计柱，不能仅按无字或重复删除。
  指纹提取不生成页面位图或PNG文件；此阶段仍有PDF对象解析与原生图片摘要计算开销。
- 完成关联后，图题去编号后至少8个中英文字符（排除通用短题），或OCR至少24个字母/汉字且至少8种不同字符，
  或可靠关联正文至少60个中英文字符，作为原文已有检索入口的启发式条件；共享章节、来源说明和纯数字不凑字数。
  通用短图题加至少16个中英文字符、至少8种不同字符的OCR也可直接提供检索入口，避免重复解释已有业务环节。
  图题依据关联关系识别，兼容解析器把真正图题标为heading的情况。
  GDP/GMV等明确指标短题、业务图题配至少12字且8种不同字符的OCR，以及至少两项数值和数量/金额等双轴名称，
  也优先沿用原文。这仅说明已有检索词，不说明图中数据已被完整读出。
- 有主题线索且文字不足的图片进入候选，带数值及百分比/单位的主题图优先，其次按原生正文引用、弱图题、业务OCR线索分配名额；
  已有相同模型/提示词/输入图片/上下文的有效解释直接复用，不占本次新调用名额。
  缺少主题线索、孤立短品牌文字及未确认的边缘小图保留证据和可用原文，暂不付费增强。
  小尺寸、OCR为空和普通照片本身均不是硬过滤理由；不执行表格视觉增强。
  只有零散概念词或短标签的图片不再凭业务关键词进入候选；无独立图题的OCR须同时有至少两项数值和指标/主题线索。
- 关联恢复图框内部上方的短标题，允许明确图题适度偏离绘图区中心；“资料来源”统一作为来源。
  原生关系仅在“边缘小标识错挂下方明确图题，且同页有唯一接收大图”时释放并重新关联，原始关系变更保留诊断。
  普通图块仍保留原生引用优先，歧义图题不强行挂接。技术流程/架构图保留原文与坐标，无数字不构成删除理由。
- `INGESTION_VISION_ENABLED=false` 时仍执行去噪和保留原文；仅开启后对候选调用模型，
  `INGESTION_VISION_MAX_FIGURES` 是上限而非配额。质量审计保存 `figure_selection`，
  开启增强时额外保存 `figure_vision_selection` 的选中/复用ID与实际HTTP请求尝试数。

阈值只用于控制成本，不能保证图片重要性判断或召回无损；主题不明的保留项应优先人工抽样。
真实三份研报387个图块的规则重放、测试和限制见[图片筛选验证](../../docs/figure-selection-validation-2026-12-16.md)。
219项人工标签回归及两份新PDF的真实解析/图片回取结果见[v2验证](../../docs/figure-rules-v2-validation.md)。
进一步收紧付费准入后的7图回归、3份完整PDF（23页）隔离建库与存储结果见[完整PDF验收](../../docs/visual-admission-fullpdf-validation-2026-12-17.md)。
其中28个暂缓增强图块已逐图对照9个原页核查，无需新增视觉调用；详见[核查与回归](../../docs/figure-defer-review-2026-12-17.md)。
`eager` 可恢复预生成模式；直接构造 `JsonDocumentStore` 的默认值保留兼容行为，正式Runtime显式注入模式。
旧产物不会自动迁移或回收；恢复被暂停的全量建库前，应先明确是否需要重新解析已登记文件。
本轮只接入正常建库链路，未新增独立视觉补跑入口。已有登记只比较文件MD5，改变筛选策略或视觉开关不会触发重新解析。
未来补跑需要明确的文档级更新用例，同步处理新增/过期向量、SQLite/全文索引、建库状态与相关缓存，
无需更换向量库，但需要明确的文档级更新与失败恢复边界。

在线回取由RAG独立管理：先校验命中页/质量状态，再验证源文件版本，按需渲染单页目标区域。
图片Redis与限流/预算Redis独立，TTL和LFU约束缓存容量；不可用时仍走有界渲染队列。
同图请求合并只覆盖当前Knowledge服务进程，符合本项目单进程拥有本地知识库的部署方式。
图片缓存不是持久化证据，源PDF及其版本必须长期保留。首版每次回取仍计算源文件SHA256，
因此热缓存避免渲染但仍有源文件顺序读取成本；如后续采用不可变文件存储，可再优化校验缓存。
后续原PDF全链路、真实Redis、并排图边界和解释标记验收见[完整记录](../../docs/deferred-images-final-acceptance-2026-12-16.md)。

```text
ingestion/
├── runtime.py                       # 组装建库流水线及 Docling 转换生命周期
├── service.py                       # 扫描、增量判定、调度、批量写库和索引变更通知
├── conversion.py                    # Docling 任务容量、串行子进程、超时和临时文件回收
├── parsing.py                       # 单文档解析、质检、图文增强和检索单元生成
├── pdf_routing.py                   # Local / Docling 路由、单向质量接管
├── quality.py                       # 来源、结构、资产质检及局部隔离
├── contracts.py                     # ParseRequest / ParseResult / ParsedChunk
├── observability.py                 # 建库计时与进度
├── document_processing/
│   ├── contracts.py                 # 原始 Block、关联、资产和 RetrievalUnit
│   ├── processing.py                # 正文、表级/行组、图文/OCR、视觉摘要检索表示
│   ├── figure_context.py            # 图表题注、同页章节的保守关联及阅读区域规则
│   ├── navigation.py                # 目录识别与过滤
│   ├── noise.py                     # 作者/联系栏、声明区段、重复边缘文字的保守标记
│   ├── adjacency.py                 # 正文邻接、相邻表格及唯一标题的图表检索单元引用
│   ├── bridge.py                    # 检索单元转 ParsedChunk 并携带溯源
│   └── storage.py                   # 完整原文、结构化文档、图片和响应资产
└── infrastructure/
    ├── storage.py                   # 增量清单、向量生成和 Chroma / SQLite 写入协调
    └── parsing/
        ├── local_pdf.py             # 本地 PDF 异步适配器
        ├── local_document.py        # PyMuPDF / pdfplumber 结构提取
        ├── docling_pdf.py           # Docling 协议适配、分段提交、重试与结果合并
        ├── docling_worker.py        # 模型转换子进程；所有生产任务执行完整修复
        ├── docling_converter.py     # 固定版本、转换阶段挂接、修复整合及审计
        ├── docling_repairs.py       # 跨行匹配、列校正和图片父子候选规则
        ├── docling_document.py      # 原生 JSON 与修复审计转统一文档
        ├── figure_context.py        # 源 PDF 字符验证及扩展阅读图渲染
        ├── figure_vision.py         # 可选视觉摘要、审计与失败回退
        ├── document_support.py      # 来源身份、坐标和裁图
        ├── tokenization.py          # 实际 Embedding Tokenizer 的惰性计数器
        └── other_documents.py       # 非 PDF 文档解析
```

## 正式调用链

```text
Knowledge /api/v1/ingestions
→ LocalIngestionService → IngestionPipeline
→ DocumentParsingService → PdfParserRouter
  → Local，或 Docling 客户端 → docling:5001
    → knowledge.server:create_docling_app（仅协议）
    → conversion.DoclingConversion → docling_worker
    → docling_converter / docling_repairs → 原生 JSON + repair_audit
→ 来源和结构质检 → 图文关联、扩展阅读图 → 可选视觉摘要
→ DocumentProcessor → RetrievalUnit → ParsedChunk → KnowledgeDocument
→ Chroma / SQLite → 增量清单与索引变更通知
```

模型进程与在线 RAG 进程保持资源隔离，但没有独立修复项目、额外修复端口或另一套算法。协议层遵守既有架构边界；本模块不导入 FastAPI、Agent 或在线 RAG 实现。

## 能力与边界

- 默认 Compose 的 Docling 入口执行跨行匹配、列编号校正和图片父子候选处理，不补造跨度、数值或图题。图片子候选无法唯一对应最终图块时，撤回该页段的自定义拆图，从原PDF重做一次，采用Docling原生图块；表格修复继续生效。
- 图片恢复只捕获明确的 `PictureAssociationError`，每次转换任务最多回退一次，沿用任务总时限。模型异常、超时、表格审计错误或回退转换不完整仍失败；不删除异常后沿用半修复文档。
- 成功拆分继续保留 `selected_child_refs`；撤回时 `pictures` 为空，失败候选、页码、匹配数量保存在 `picture_fallback`，最终 `picture_strategy=docling_native_fallback`，统一解析层输出 `docling_picture_split_reverted` 诊断。原生图块不保证自动补全解析器漏识别的图片。
- 本次真实失败页段及统一解析回放结果见[图片拆分撤回验证](../../docs/docling-picture-rollback-2026-12-16.md)。
- 修复前后单元格及候选依据随原生响应保留；修复表格标为 `uncertain`，不会被当作已确认结构。
- 图文关联保留原始文字 ID、关系及依据；阅读视图不覆盖原图，视觉摘要独立于 OCR，默认关闭。
- Docling 失败不回填已失败的 Local 结果；文档级错误拒绝入库，块级错误隔离，写库状态及增量清单沿用现有一致性保护。
- 转换进程只处理上传的临时 PDF，不打开 Chroma、SQLite 或正式证据库。知识资源仍由 Knowledge 主进程管理。
- 转换子进程默认关闭 Torch 编译（`DOCLING_INFERENCE_COMPILE_TORCH_MODELS=false`），保留相同 OCR、表格、标题和修复模型；6 页分段及串行隔离方式保持不变。性能与内容对照见[解析性能验证](../../docs/docling-performance-2026-12-16.md)。
- `scripts/docling_validation/` 只负责样本、对照和验收；`baseline` 仅用于实验，不是生产默认。
- 更新代码与部署不会自动重建已有索引。真实验证应使用独立临时语料、证据、Chroma、SQLite 和增量清单。

## 图表检索上下文与标题回取

`RelatedContext.title_ids/text_ids` 保存关联原文引用，`layout_ids` 标明其中哪些由版面推导；旧 JSON 缺少该字段时按空集合读取。原生标题优先；新增表题只接纳同页、坐标贴近且归属唯一的短文字，章节/公司只取同页上方明确的短标题。歧义、跨页版面推导和隔离块不参与新增关联。推导结果保留原文 ID，并标为待核验。

`DocumentProcessor` 将这些原文及源文件名生成有界主题前缀，默认最多 96 Token，连同表头和原始行组或图片 OCR 计入 448 Token 总预算。图片切片重复主题；长表优先保留表头与数据行，必要时缩短主题。关联不确定与表格结构不确定分别处理，不因新增题注而宣称单元格对应有误。完整关联原文、单元格和图片仍保存在证据目录。

`adjacency.unit_links` 为唯一归属的独立标题写入 `linked_evidence_*` 引用，指向具体行组或图像检索单元；共享章节不承担此职责。在线 RAG 精排后沿这些引用只读回取：复核同文档、同页、目标块、反向标题引用、质量状态和查询过滤，表格按问题词选择行组，图片按原图块去重。每个标题最多引用 32 条、每次最多读取 64 条；无有效引用则保留原标题结果。实际图表保留自身 `chunk_id` 和页码，内部记录标题锚点，评测保留回取前的精排快照。

正文邻接使用 `adjacency_version=3` 和 `section_id`：章节取自原始标题块，标题合入正文后仍保留边界。
只连接可靠的正文，允许跳过可靠的文字页眉页脚；图表、目录、隔离块及其他被抑制文本仍会断链。
相邻表格引用可跨过上述页眉页脚，但仍限同页同章节；仅上下文关联不确定不会否定表格结构。
这些改动只更新引用元数据，不改变 Chunk ID、正文或向量；Agent 在临时模型输入中校验并按额度补充，
旧关系不自动升级，普通哈希增量不会处理未变文件。

这项回取是在线检索职责，实现在 `knowledge/rag/infrastructure/corpus.py`，通过 `rag/runtime.py` 注入 `rag/application.py`；建库只生成内容与引用，两侧没有互相导入。已有索引不会自动出现新前缀与引用，需要重新生成索引、Chunk 库和相应清单。

## 轻量去噪

Local 与 Docling 在统一处理层执行 `noise.annotate_noise`：明确作者/联系字段、独立执业编号或邮箱、已确认声明/评级区段、报告类型标签及跨页重复边缘文字写入 `BlockInfo.issues` 的 `retrieval_noise:*` 标记。原文、角色、坐标与资产不删除；分块前跳过这些文本，质量报告记录块 ID 和原因，并检查它们没有重新混入检索单元。

声明区段按同页块顺序处理，遇业务标题、风险提示或图表边界停止；不按最后若干页整页删除。重复边缘文字要求固定位置、多页重复；普通数字、公司名、短文本和风险内容不按长度或词名直接删除。图表原生关联、题注、公司章节及图内文字优先保护，因此图像/表格区域重叠的作者栏可能残留。普通未关联小标题可与同页后续正文合并，原始 block ID 共同保留；图表标题继续保留独立入口与回取引用。

噪声在图文关联与可选视觉增强前也会被标记，防止声明或联系字段被新关联为主题。纯噪声文档通过正式流水线返回 `skip_reason=noise_only`；被隔离的事实块不能借此被误报为正常跳过。没有新增模型、网络调用或配置开关。已有库需重新生成检索单元和索引才会生效，详见[轻量去噪验证](../../docs/ingestion-noise-validation-2026-12-16.md)。

2026-12-16 实测：四份完整报告的真实解析产物重放后，单元从 1,100 条降至 1,043 条；143 个文本块带抑制依据，作者/联系标记文本由 16 条降至 2 条，声明/评级说明由 8 条降至 0 条；427 条原有数据行全部保留，真实本地 BGE 固定 15 题仍命中 15/15。另三份、35 页报告扩样的 20 项标注噪声抑制 17 项、9 项有效业务内容全部保留；姓名和图表保护区域仍有残留。相关离线回归 279 项通过。

## 配置与验证

使用根目录 `docker-compose.yml` 的 `ingestion` profile，不需要额外 Compose 文件。依赖和版本、API Key、超时及模型配置见根目录 `.env.example`、`docs/configuration.md` 和 `docs/deployment.md`。

离线回归入口：`tests/test_docling_conversion.py`、`tests/test_docling_repairs.py`、`tests/test_docling_pdf_parser.py`、`tests/test_table_column_alignment.py`、`tests/test_figure_context.py`、`tests/test_figure_vision.py`、`tests/architecture/` 和 `tests/api/`。

2026-12-15 收敛验证：相关建库、协议、Runtime、架构和完整离线 API 回归共 232 项通过。固定 Docling 镜像内用合成单页 PDF 完成离线真实转换，确认执行 `both` 修复并保留表格数值；其真实响应在 new_agent 中重放至完整建库流水线，临时 Chroma / SQLite 写入 4 条检索单元，BM25、向量 ID 回填、目标表格原值回读及重复建库跳过均通过。后续流程使用确定性假向量及字符计数器，只验证接线和存储，不代表真实 Embedding 的检索质量或图表修复准确率。未重建正式库、未调用外部视觉 API，也未重启现有业务服务。

随后完成四份完整 PDF、122 页的真实解析和本地 BGE 检索复测：4/4 建库完成，1,048 条检索单元；固定单元格和图题单位检查通过，跨行关系仍有两处偏差；15 题精确目标块 Top-3 命中 8/15。完整范围、逐项结果、失败分析及原始产物位置见[完整 PDF 与 RAG 复测](../../docs/ingestion-recheck-2026-12-15.md)。

针对该轮缺口补齐主题上下文与唯一标题回取后，复用真实解析产物重建独立临时库：1,100 条单元，原先 427 条非表头数据行全部保留，最大 448 Token；同一 15 题原始 Top-3 为 14/15，标题回取后为 15/15，原有命中无回退。相关离线回归 251 项通过。没有重新执行 Docling 或覆盖正式库；已知跨度偏差与隔离表保留。实现、对照和验证边界见[图表上下文与标题回取](../../docs/ingestion-context-fix-2026-12-15.md)。
