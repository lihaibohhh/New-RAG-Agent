# 建库文档处理包

本包负责结构化解析文档到RAG检索单元的处理框架。输入是已经转换到统一契约的
`ParsedDocument`，输出是`ProcessingResult`；`to_parse_result`可桥接现有
`ParsedChunk → KnowledgeDocument`入库流程。

```text
Local / Docling（原生结构化入口）
    ↓
ParsedDocument / TextBlock / TableBlock / FigureBlock
    ↓ 校验＋显式文本/标题关联
DocumentProcessor
    ├─ 原始文档 → JsonDocumentStore
    └─ RetrievalUnit → to_parse_result → ParsedChunk → 现有入库转换
```

## 模块与边界

- `contracts.py`：类型化文档、块、单元格、来源区域、资产引用、上下文、检索单元和处理诊断。
- `processing.py`：同页连续文本合并、Token预算切片、表级/行组入口、图片文字入口及目录导航入口。
- `bridge.py`：与现有`ParseResult/ParsedChunk`契约转换。
- `storage.py`：文档JSON的类型化保存/读取，以及显式提供的文件字节保存/读取。

正式PDF路由和Runtime现已使用`parse_document(request, store=...)`结构化入口，
由`DocumentParsingService`保存证据、运行本包并桥接既有入库契约。旧适配器的`parse()`及直接分块实现已移除；解析器仅提供`parse_document`，非PDF和桥接继续使用`ParseResult/ParsedChunk`契约。
坐标、原PDF页码、原生标签和已识别图像区域由结构化适配器转换并保存；本包验证统一契约，不从Markdown
猜回原始表格、不推断邻近上下文或跨页表头，不调用OCR、VLM、Embedding或精排服务。
统一重新建库，不设计新旧Chunk并存。RAG不得导入本包内部类型；表格读取使用公共TableEvidence契约，图片在线回取仍未实现。
输入blocks的顺序由解析适配器提供，本包不根据bbox猜测阅读顺序。当前提供统一检索文本和结构化引用，尚未实现加权多字段检索。

## 调用示例

以下对象由上层显式注入：`parsed_document`、`evidence_dir`、实际Tokenizer对应的`count_tokens`。
正式Token计数不能用字符数替代。不要在模块导入时加载Tokenizer。

```python
from knowledge.ingestion.document_processing import (
    DocumentProcessor, JsonDocumentStore, to_parse_result,
)

processor = DocumentProcessor(count_tokens=count_tokens, max_tokens=448)
result = processor.process(parsed_document)
store = JsonDocumentStore(evidence_dir)
store.save(result.document)
parse_result = to_parse_result(result)
# parse_result再交给现有parse_result_to_documents；此处不自行打开向量库。
```

可通过`process(document, contexts={block_id: RelatedContext(...)})`合并已确认的显式关联。
`RelatedContext.text_ids`指向正文、表注等文本，`title_ids`指向标题/题注；只存ID，
不修改原始单元格或OCR。检索视图可以包含带来源页标记的关联文本，并单独限制其预算；
视图缩短会产生诊断，原文和完整引用仍保留。

## 首版策略

- 原始块和资产不按Embedding窗口截断；检索单元必须满足注入计数器的Token预算。
- 同页连续正文合并；图片、表格、目录、页眉页脚及页边界阻断文本合并。
- 表格生成一个整表入口和若干行组入口，每组仅表达一次显式表头；跨行单元格覆盖的行不拆散。
- 同一父表中列范围和文字都相同的显式表头只在检索视图中折叠；不同列的同名表头与真实重复数据行保留，原始单元格不删除。
- 超限原始行保留在父表，记录`table_row_not_indexed`；不静默截断或拆出大量单元格索引。
- 无表头不猜测首行；缺结构、缺图像资产、无图片文字入口均记录诊断。
- 确认目录标为`role="toc"`，默认不生成任何检索单元；重复页眉页脚也不单独索引，原始证据保留。
- 图片使用已有OCR与显式关联文本/标题；无文字图片保留，但不能宣称已经可语义检索。
- Block主体来源页与关联文本来源页分开保存；不把第39页表注当作第40页的原文。

2026-12-07最新简化初版[最终验收](../../../docs/ingestion-final-acceptance-2026-12-07.md)：11份报告18页、102次真实模型调用，26题旧21/26→新25/26；常规题21/25→24/25，压力题0/1→1/1。371项离线回归通过。入口全部≤448 Token，本轮精排候选均未超窗；续表漏召回仍存在，图片理解与复杂语义未补齐。支持按用户简化范围冻结初版，正式库未重建。

下列为质量分层与短表收敛前的历史效果对照：详见[首轮评估报告](../../../docs/ingestion-evaluation-2026-12-07.md)。
新链路索引条目全部≤448 Token，原生评级表708个单元格保留；但评级问答仍为新旧5/8，其他报告数值题9/11→6/11。
表头未确认导致租赁页包整份拒绝，另有单位未关联、错页召回与补表成本上升；功能框架完成不代表效果验收通过。
本轮未修改正式处理逻辑或重建正式库，下一步先修复这些已验证断点。

`block_ids_json`、`context_text_ids_json`、`context_title_ids_json`、
`context_source_pages_json`、`asset_ids_json`编码为JSON字符串，以通过现有标量metadata过滤。
行组另存`row_start/row_end`。桥接时保留`reading_order_reliable=False`阻止旧逻辑猜测，
旧版本1关系生成已移除；由`adjacency.py`依据完整Block序列生成`adjacency_version=2`的正文邻接与相邻表格引用。

`JsonDocumentStore`构造不创建目录；`save/save_asset`才写入调用方指定的位置。
保存的资产以内容哈希命名，文档与资产采用原子写入；`load_asset`在有哈希时校验内容。
资产引用本身不证明文件存在，普通`document.validate()`不读取文件。
本包是同步处理库；异步调用链应通过现有工作进程或`asyncio.to_thread`执行Token处理与文件I/O。

本轮不改变现有RAG查询返回字符上限；表格另有有界行组读取，图片在线回取未实现。工程贯通不等于真实PDF抽取和模型理解质量验收。

## 第二步：原生解析接入

`LocalPdfParserAdapter.parse_document`通过PyMuPDF和pdfplumber提取原始文字、单元格跨度和图片区域，不加载Tokenizer、不生成Markdown。
不再按首行宽度裁剪更宽的数据行，也不删除短文本；不擅自把第一行认作表头。
PDF库坐标不一致时保留原始矩阵与未知位置标记，禁止凭错位区域删除正文。Local目前定位嵌入图片，不承诺识别所有矢量统计图。

`DoclingServiceAdapter.parse_document`使用`/v1/convert/file/async`请求JSON，复用分页、轮询和重试机制；不请求上游Chunk。
原生texts/tables/pictures映射为三类Block，图题、脚注和父标题只沿显式引用关联；图片内有明确归属的文字收进ocr_spans。
分段引用以segment命名空间隔离，页码映射回原PDF；源PDF保留路径与指纹引用，原生分段响应和图片预览保存到注入的Store。
转换只启用常规布局、表格及按请求选择的OCR，显式关闭图片描述和图表数据抽取，不调用远程VLM。

```python
parsed_document = await parser_adapter.parse_document(request, store=store)
result = processor.process(parsed_document)
parse_result = to_parse_result(result)
```

该底层调用形式供定点实验使用；正式流程的接线见下节。代码接线不等于已重建正式知识库或已部署到正在运行的容器。

已知边界：底层字段错位或未识别的目录不会因dataclass自动修复；缺失/冲突结构保留原生JSON与告警，不伪造单元格。
多区域图表仅生成首区域预览并明确标记，其余原页区域和源PDF仍保留。普通结构校验不等于财务语义正确率。

## 正式编排接线（第三、四步简化版）

`knowledge/ingestion/runtime.py`注入`JsonDocumentStore`、`DocumentProcessor`与可序列化的惰性`TokenizerTokenCounter`。
`DocumentParsingService.parse`的PDF路径为：路由原生文档 → 保存文档 → 统一处理 → 保存处理后文档 → 桥接ParseResult。
其余文件格式继续使用既有适配器。保存/Token处理在线程中执行，不在模块导入或对象构造时加载Tokenizer；Windows worker可通过spawn传递。

`PdfParserRouter.parse_document`沿用预检选路、OCR策略和页数上限，正式结构化路径使用单向质量接管；旧Router/适配器`parse`兼容分支已移除。
本地质量检查按原始文字、单元格、既有OCR计算，单元格只计一次；纯图片不冒充文本密度或文本页覆盖。
基础指标用于发现明显空白/乱码；新增结构、原页表格覆盖与检索入口准入见下节。路由原因/OCR进入ParseResult和索引元数据，解析及处理诊断写入建库日志。
表格/图片的显式上下文、行范围、块ID和资产ID经过桥接保留；证据保存失败不会返回可写索引的结果。
新单元通过Block级关系恢复正文邻接，图片、表格、目录、章节和不可靠边界阻断正文连接；不再依靠旧Chunk序列猜测。

证据目录由`IngestionSettings.evidence_store_path`及`INGESTION_EVIDENCE_STORE_PATH`控制，默认`./data/knowledge/evidence`。
Docker固定为`/app/data/knowledge/evidence`，复用已有`./data/knowledge`持久化挂载。原生JSON和图表资产按哈希共享；源PDF不复制到此目录。
`ParsedDocument.source_pdf`保存`SourcePdfRef(relative_path, sha256, size_bytes, root_path)`，由`JsonDocumentStore.reference_source_pdf()`创建。
服务注入`KNOWLEDGE_SERVICE_INGESTION_ROOT`作为根目录，`resolve_source_pdf()`在该根目录内定位并核对大小和SHA256；离线调用可使用记录的根目录。
移动语料需保留相对路径并配置新根目录；源文件缺失、修改或越界会使需要原PDF的校验失败。备份需同时包含源语料、证据、Chunk库、向量库和哈希清单。
此阶段未提供自动清理或跨存储事务；写索引失败可能留下可重试的证据文件。

采用统一重建，不增加新旧数据自动兼容分支。现有增量清单仍按文件内容哈希跳过未变文件，
因此部署新代码本身不会重处理旧PDF。之后验收/重建必须同时指定新的证据目录、Chunk库、向量库和文件哈希清单，
不能只更换向量库而复用旧清单。本轮没有清理正式清单、写正式库、重启或部署正式服务。

沿用既有`DOCLING_CHUNKING_MAX_TOKENS`和`DOCLING_CHUNKING_TOKENIZER`配置统一处理层，当前448预算已包含特殊Token。
旧`DOCLING_CHUNKING_MERGE_PEERS`和`DOCLING_PRESERVE_TABLES`配置已移除；统一处理层规则不变。

本阶段已增加下述共享目录规则；仍未实现完整目录重建、Local表头语义恢复、续表继承、视觉模型、视觉向量、多字段加权召回或图片在线回取；RAG查询返回字符上限仍然适用。

## Local与Docling共享目录规则

`navigation.py`提供无模型依赖的`classify_navigation`；两个解析器不各自维护目录正则。
Local复用已提取的原页文字，在`find_tables`、表格质量预检和图片裁剪之前判断；确认后只保存一块导航文字及原页快照，继续下一页。
Docling在原生JSON适配时使用同一原页文字规则，确认页面的块标为`toc`，跳过无用的图表裁剪；原生单元格和完整响应仍保留。
原页没有可读文字时，Docling允许用原生/OCR文本和单元格作同规则判别，但未新增OCR或视觉调用。
可读原页的文字坐标优先于整表bbox，避免把页底“目录”误当作页首标题。路由器消费适配器的标记，不再重做一次失去坐标的分类。

初版需要两类证据同时成立：页面顶部35%内有独立的“目录 / Contents / Table of contents / 图表目录”等标题，且有至少3条不同的短章节式条目。
编号支持中文、阿拉伯数字及多级编号，也支持点线连接的标题与页码；不强制每条都带页码，以覆盖汽车报告样本。
没有坐标的原生文字只在前12条中检查标题。去重后不足3条、仅标题、普通正文的“投资目录”、单独“附录”、密集财务数值行都不能独立确认目录。
不推断无标题续页，不用上一页目录属性自动扩散。Docling原生`document_index`标签可标记自身块及显式子块，但不会仅凭标签排除同页其他正文。

确认目录后，统一处理层生成0条检索单元，不走表格整表/行组入口，不作为图表标题或正文关联内容暴露；邻接关系仍由原始Block序列保留目录边界。
原PDF引用和原生快照照常保存；Docling的原生表格可以继续以`TableBlock(role="toc")`保存证据，但不再作为事实表参与质量检查、分块、召回或表格回取。
全篇仅目录/家具、且块区域覆盖全部原页时，仍需原始资产与结构检查通过，才返回`skip_reason="navigation_only"`，审计为`status="skipped"`。
建库Worker将其作为主动跳过处理，保存内容哈希、不写索引；同一文件下次扫描不再重复解析。普通空结果和解析失败不更新成功哈希。
写入器改为首次实际写入时惰性初始化，因此纯目录批次不加载Embedding、不创建索引；现有建库前置服务就绪检查仍保留。
混合文档的密度/覆盖检查排除确认目录页，避免目录页不产生事实文本而触发Local不合格；其他页面仍经过原有准入门槛。

本版按页排除：目录页上附带的解释性正文也只保存在原始证据里，较长混合内容带`navigation_mixed_page_omitted`诊断。
例如汽车目录左侧的BEV/PHEV说明也不入事实索引；这是优先阻断误表和膨胀的明确取舍，不宣称这部分说明已可检索。
扫描目录依赖已有OCR结果，缺标题/异常编码/复杂续页可能漏判；不承诺识别所有目录，不负责完整提取目录层级及跳页关系。
未新增依赖、配置项或模型调用。此行为只对重新解析的文件生效；统一重建仍需新证据目录、索引/Chunk库和哈希清单，正式库未改动。

目录回归见`tests/test_navigation_ingestion.py`，冻结页包复核脚本见`experiments/pdf_ingestion/navigation_verify.py`。
本轮新增27项目录用例，与解析、表格回取、上下文、离线API及架构测试合计351项通过；Ruff与17份Python文件的语法编译/Python3.10语法检查通过。
最终真实页包证据：`C:\Users\24842\AppData\Local\Temp\pdf_navigation_qgr14tt0\report.json`。
9份冻结页包共13页，Local重新解析、Docling缓存原生响应重放；两份目录页在两条路径均为0事实表/0检索单元，正式解析服务返回主动跳过、审计skipped。
汽车目录对应原报告第2页，SPD目录对应原报告第3页；另7份非目录页包未出现目录标记，评级表等事实表未被本规则排除。
这不是全语料召回率或漏判率统计，也不是新一轮Docling在线解析。原页渲染核验位于系统临时目录`navigation_visual_ccc08fcfb808481dae718f536ae0803c`。
初次验证脚本将SPD预期写成非目录并断言失败；查看原页后确认它是多级目录，再修正验证预期，未为通过该断言而收窄目录规则。
本轮未调用真实LLM/Embedding、启动或部署服务，也未修改正式库、增量清单或原始PDF。

## PDF质量路由与入库门槛

正式路径为：抽样预检选择初始解析器 → Local全文检查/按页早停 → 必要时Docling整篇接管 → 统一处理及最终准入 → 写索引。
`knowledge/ingestion/quality.py`统一管理QualityFinding/QualityReport，错误与告警分别记录；不引入模型打分、路由Agent或新依赖。

2026-12-07质量分层已接入。`QualityFinding.scope`区分document/block；未指定scope的错误默认按文档级处理。
`QualityReport.accepted`仅表示无文档级阻断，不能解释为所有块都可靠；`needs_takeover`另行决定Local是否需要Docling重试。
块级决策保存为`BlockInfo.quality_state/quality_reasons`：

| 状态 | 条件 | 索引与回取 |
| --- | --- | --- |
| usable | 通过当前结构检查 | 正常分块，符合短表预算时可自动补充；不承诺语义全正确 |
| uncertain | 表头未确认、数据列表头未覆盖、原页文字覆盖无法核验 | 保留原始行列，检索视图与显式读表均显示“关系未确认”；不猜表头、不自动补表 |
| excluded | 可定位的缺结构、显著原页文字遗漏、来源未知等块级错误 | 保留原始块/资产，停止索引、邻接补表及父表回取 |

原PDF或原生资产不可用、整体解析未完成、源页数不一致、全文无有效结果，以及处理层错误曝光隔离块/未确认表缺少提示，仍按整篇失败处理。
保留完整Block序列，不因隔离块被排除就连接两侧正文；被隔离的关联文本也不进入其他表格的检索表示。
路由原始候选、处理前后检查和最终审计仍保留。Docling通过文档级准入后，局部错误在处理层隔离；Local已早停的部分候选始终作为失败候选，不在Docling失败后回填。
最终审计用`accepted/accepted_with_warnings/accepted_partial/rejected/skipped`记录结果。入库Chunk携带块质量状态及文档隔离/未确认计数；批次`IngestionReport.details.quality_files`逐文件报告警告或部分可用状态。
批次顶层completed表示写入流程完成，不表示全文完整或数据完全正确。部分可用文件成功写入后更新已处理哈希；后续升级按用户约定统一重建，不自动循环重试。

- Local质量未通过或解析异常时，启用的Docling最多接管一次；传递原始完整PDF路径，由Docling自行分段，不混入Local的块。
- Docling关闭时需要接管的Local候选不能绕过检查；Docling整体失败或文档级不合格时整篇隔离，strict_mode=false不允许回填失败Local。Docling局部缺陷按上表处理。
- local模式/显式Local表示初始选择，不绕过准入；启用Docling时仍可接管。Docling初始失败不再反向回退Local。
- 原始结构校验、必需的原PDF引用及原生快照资产、来源区域、源PDF页数、原生解析错误，以及事实表的结构/表头/数据列覆盖，共用于两种解析器；源PDF或原生资产不可用时不允许通过。
- 表头未知是保守的“字段关系未确认”，最终可带提示入库；合法无头续表也不自动继承上一页表头。Local仍可据此请求Docling重试。
- 原页文字可用且坐标可靠时，归一化表格区域的文字与单元格内容，做字符多重集覆盖核对；缺失至少8个字母/数字且超过2%时隔离该表，Local据此接管重试，较小差异仅告警。宽表、空格和空单元格本身不构成错误。
- 此覆盖检查能发现已知的主体/末列遗漏，但不能发现所有错列、数字替换、阅读顺序或OCR问题；扫描页/未知位置只能标记覆盖未核验，不伪造完整性结论。
- 统一处理后再次检查原始证据，并检查有无检索入口、非空文本/表格是否被索引。超限行组保留父表可读取时明确告警，不静默截断。

按用户建议，正式路由调用Local时启用`precheck_tables=True`：每页优先提取并做便宜的表格结构/关系标记检查，首次发现需重试项就保存部分候选并停止后续页面/图片/正文处理。
通过文档仍完整提取并排序后生成Chunk，早停结果只作为拒绝候选保存；原始PDF完整保留，不产生部分文档入库。
不做额外全书两遍扫描，也不改变已通过文档的Block/Chunk顺序。Local底层直接parse_document默认关闭早停，供独立诊断使用。
当前Local不确认表头，因此多数带事实表的研报会保守早停并交Docling；这属于本版质量策略，不是声称已精确判断所有表格错误，也没有宣称实测时延改善比例。

审计位于注入证据目录的`quality/<文档ID哈希>.json`，含来源、选路原因、各次候选的检查结果及不可变JSON快照资产引用。
Local候选不会因Docling覆盖规范文档JSON而丢失。状态accepted仅表示通过准入，不代表索引事务已提交；rejected或尚未完成准入的候选不返回可写入的Chunk。
`_parse_one`遇到拒绝返回失败而不返回文档，原文件不会因失败而更新成功哈希；fail_fast=true终止批次，false跳过该文件并保留审计。

质量路由首轮验证（分级改造前）：新增`tests/test_pdf_quality_gate.py`，与相关API/架构/上下文/解析回归合计324项通过；9份改动Python文件语法编译/Python3.10语法与Ruff检查通过。
覆盖真实生成PDF的主体和末列遗漏、宽表不误判、未知表头/未覆盖列、所有模式下准入、接管一次、故障无回填、最终门槛、Local早停和已通过文本顺序不变。
真实证据为`C:\Users\24842\AppData\Local\Temp\pdf_quality_route_dki2xfbr\report.json`：两页评级页包（对应原报告39/40页），Local仅处理至第1页即早停，Docling真实重解析整个输入，两表27×12/32×12、324/384单元格，最终35条入隔离SQLite的检索单元全部来自Docling，最终检查无发现项。
首轮Docling冷启动ReadError证据保留于`pdf_quality_route_jbhnldjx`，审计rejected、无索引写入，未回填Local。它是服务冷启动故障，不计为解析质量失败。
独立实验容器验证后停止；本轮未调用LLM/Embedding、修改依赖、部署正式服务或重建正式库。原始解析通过门槛不代表此前真实LLM全页计数错误已解决。

质量分层本轮验证：新增9项隔离/降级用例，相关回归合计366项通过，包含API和架构规则。覆盖Local未知表头接管、Docling降级、隔离块旧引用不可回取、提示不可丢失、邻接/上下文不可绕过、全隔离不能报空成功，以及部分入库汇总/哈希处理。
真实证据为`C:\Users\24842\AppData\Local\Temp\pdf_partial_quality_cm67qiwd\report.json`：9份页包13页回放，租赁页包从拒绝改为27条入口、4张表均保存，其中2张uncertain；显式读表有提示，BM25召回包含21.1的内容。所有入口≤448 Token。
另以真实Local解析评级页包，仍第1页早停并整篇交给缓存Docling原生结果，最终35条均来自Docling；原始缺列未因降级而放行。
本轮Docling为原生缓存重放，未重跑在线转换，也未调用LLM、Embedding或评估复杂语义/范围查询。未部署、重建正式库或启动Docker。
借鉴[RAGFlow的块级启停管理](https://github.com/infiniflow/ragflow/blob/main/docs/guides/dataset/chunk_parsing_results_and_knowledge_fragment_management.md)，本项目质量规则为本地实现，无新增RAGFlow服务或依赖。

## 正文命中与表格证据闭环

首版保持表头/单元格为表格检索依据，沿用已有显式标题关联，不新增标题猜测或图片语义模型。
正文合并时保留章节边界；正文单元之间只连接原始Block连续、同页或直接连续页且可靠的内容。
正文与表格只记录同页、原始Block直接相邻的`adjacent_table_block_ids_json`，不跨图片、目录、不可靠顺序或不同页面建立表格关系。
同一原始正文拆成多单元时，仅边界单元指向表格，其余正文可通过正文邻接获得补充。

Knowledge公共服务新增`read_table_evidence`，HTTP为受既有Key保护的`POST /api/v1/table-evidence`：

```json
{"anchor_chunk_id":"原始命中ID","table_block_id":"可选表格块ID","row_start":0,"row_end":null,"max_chars":4000}
```

仅可读取该命中的原始父表或已记录的相邻表格，核对文档ID与来源；不接受任意文件路径。
RAG通过共用的`foundation/document_artifacts.py`读取文件，不依赖建库dataclass。
返回TableEvidence包含实际行范围、总行数、来源、截断状态、next_row_start及解析诊断。
小表可完整返回，长表按完整行组分页，跨行主体与下属行一起返回；表头重复保留在每次读取中。
没有可靠表头时标记未知，不猜第一行。超大表头/单行组超限时明确告警，不裁出半个数值。

Agent在当前轮模型输入副本中保留最多6个正文邻居；每次RAG结果只自动补充与正文显式邻接的完整短表，最多2张，每张含来源说明不超过1200字符，合计最多2400字符。
短表按完整展示长度判断，不按行数判断。从第0行试读一次，结果部分截断、仍有续读位置或含来源后超限，均整表跳过，不自动续读。
直接表格命中不再自动扩展父表。长表原始证据、独立行组检索和显式读表能力保留，跳过仅限自动邻接补充。
原始Top-K、Redis查询缓存、原始工具消息及自动补充对应的Checkpoint账本均不改写；普通节点与Finalizer共享该步骤。
图片不新增语义处理。表格读取失败时仍保留原始命中和正常正文邻居。

用户在2026-12-07评估后收敛阶段范围：先完成上述短表策略与证据/引用框架；指定文档/页码访问属于后续工具和检索优化，本阶段不扩展测试或作为验收阻塞。
单位、期间、标题等复杂语义关联保留结构及显式引用框架，后续升级时统一重新建库，本阶段不追加推断或字段—值语义增强。
已有评估中的范围/语义失败保留为历史证据；此前5.18倍自动补表用量属于旧的6000字符策略，不代表当前短表策略已测得的成本。
短表策略后已完成上述质量分层，表头未确认改为带提示保守入库，并排除自动补表；范围检索与复杂语义恢复仍延期。
本次短表策略相关离线回归138项通过，包含API、架构、上下文与来源引用；3份改动Python文件的Ruff、语法编译/Python3.10语法检查通过。
缓存真实PDF证据验证位于`C:\Users\24842\AppData\Local\Temp\pdf_short_table_igsljt25\report.json`：评级长表两个正文入口均自动补充0，风光储短表完整补充414字符。本次未调用真实模型、Docling或Embedding，未部署或重建正式库。

模型需要继续读表时使用已有工具的可选参数：

```json
{"table_chunk_id":"原始命中或邻居ID","table_block_id":"表格块ID","row_start":14}
```

工具每次读取预算2000字符，也可指定row_end缩小范围。显式续读是新的工具调用，结果按既有工具规则进入State；
占用原有RAG/总工具硬预算，不扩大上限。相同表格和行范围受重复拦截，不同范围可按原有软额度规则续读。
工具结果和模型上下文预算不足时，整段表格正文被明确省略，保留读取引用并将next_row_start指回未展示行，避免跳读。
部分行不得用作全表计数、排序或筛选的完整依据；仍缺所需行时必须说明证据不足。

更新服务端和Agent代码并重新建库后才会生成并消费这些引用；本轮未部署正式服务或重建正式库。

## 验证记录

2026-12-06：以下相关离线回归共120项通过；正式包5份Python文件及2份测试文件的Ruff、语法编译和Python3.10语法兼容检查通过。

```powershell
conda run -n new_agent python -m pytest tests/test_pdf_raw_evidence.py tests/test_document_processing.py tests/test_docling_pdf_parser.py tests/test_local_pdf_parser.py tests/test_pdf_adjacency.py tests/test_ingestion_progress.py tests/api tests/architecture -q
```

本轮实际使用new_agent环境解释器和独立系统临时目录执行。测试中的Token计数和图片字节为离线夹具，未访问真实模型、Docling服务、正式数据库或向量库；未修改依赖。

第二步适配验证：新增`tests/test_structured_pdf_adapters.py`，与上述回归合计138项通过，含真实PDF提取、原生JSON映射、旋转裁剪、错误响应保全、分段页码/ID及Mock HTTP重试。构造原生单元格的测试不等于实际解析模型准确率。

显式集成验证证据位于本机系统临时目录`pdf_adapter_step2_mtv6xqit`：9个冻结页包的10张原生表，单元格位置/文字/表头标志均逐项一致；20个图像预览可保存；文档读回一致，使用缓存BGE实际Tokenizer生成的单元最大448 Token。该部分复用既有原生解析结果，不能称作9份文档重新解析。
另通过独立Docling v1.30.0服务真实转换评级表2页、统计图1页和目录1页，已验证转换接口与图像/标题关联；目录未被原生标注为toc的情况仍存在，本地36列误解析亦未被此层修复。首轮502来自本机环境代理，直连健康请求200、代理请求502；新结构化客户端使用直接连接。验证结束已关闭独立容器，原四个服务保持运行。没有调用真实LLM或重建正式库。

正式编排接线验证：新增`tests/test_structured_ingestion.py`，相关离线回归（含Knowledge配置、API、架构）合计194项通过。
覆盖路由/OCR、严格回退、纯图片质量检查、证据失败阻止索引结果、处理失败保全原始证据、SQLite引用和Windows spawn真实Local PDF。
最后对计数日志与避免重复保存的小改，重新运行编排/适配器相关39项测试，全部通过。
Ruff与23份Python文件的内存语法编译/Python3.10语法检查通过。Windows asyncio在沙箱内创建socketpair会挂起；离线回归在沙箱外、new_agent解释器中完成，不改变测试逻辑或服务边界。

真实编排证据：`C:\Users\24842\AppData\Local\Temp\pdf_structured_ingestion_qfsehgv4`下的`local/report.json`及`docling/report.json`。
使用缓存BGE Tokenizer和正式`_build_document_parser → _parse_one → _run_pipeline`，仅把向量写入接收器替换为隔离SQLite。
Local重新解析9个冻结页包（13页），写100单元，最大448 Token；独立Docling真实转换3个页包（4页），写37单元，最大445 Token。
写入前检查文档、Block/上下文引用及全部资产可读，原PDF引用的大小和哈希一致，保存后的单元ID/内容与重新处理结果一致。
页码按输入页包的物理页编号；报告单独记录原研报page_map，不把两种编号混用。

这些是链路与预算证据，不是召回率或模型语义准确率。Local评级表仍为36列、无已确认表头，目录页仍为表格；
26个图片块没有文字入口。Docling评级表为12列，两表324/384单元格，统计图有1个图片检索入口；目录变成14个文本块但仍未被标记为toc。
上述编排接线验证未调用Embedding/LLM，未建真实向量索引或评测召回，未修改正式库。独立Docling容器已停止，原四个服务维持运行。
复现脚本为`experiments/pdf_ingestion/structured_ingestion_verify.py`，默认仅Local，`--live-docling`才调用显式配置的Docling服务；每次默认创建新临时目录。

闭环验证（2026-12-06）：补充读表重复/软硬预算策略后，最终相关完整离线回归307项通过，Ruff及36份Python文件语法编译/Python3.10语法检查通过。
`tests/test_table_evidence_loop.py`覆盖受保护HTTP、实际SQLite引用、小表完整返回、长表遍历、跨行主体、超限不切行、未知表头、跨来源拒绝、失败降级、同轮去重及普通模型/Finalizer输入与Checkpoint隔离。
边界测试以明确名单加入此前新增的4个解析辅助模块，未删除依赖方向规则或扩大通配允许范围。

真实PDF与BM25闭环证据：`C:\Users\24842\AppData\Local\Temp\pdf_table_loop_3h8_7nf5`。
Poppler渲染并人工查看页包2页（原报告39/40页），对敏感阈值行追加放大核对：大唐国际净利润94.21，非134.21。
Local从PDF重新解析；Docling复用上轮真实转换保存的原始文档重新生成检索入口，不称作本轮重新转换。
两路线均由项目实际BM25命中正文，再经认证ASGI、HTTP客户端与模型上下文构造临时带回表格。
每次2000字符读取时，本次命中的第39页表格分别以3次/4次读完，模型输入中有表格引用，原始Top-K未改写。
Local仍提示表头未知，36列误解析未被闭环修复。该验证无向量召回/精排，不能据此声称完整生产召回率提升。

真实DeepSeek闭环：用户明确授权后，使用当前`deepseek/deepseek-flash`，仅实验显式传`thinking.type=disabled`，正式模型配置未修改。
服务默认thinking模式拒绝缺失reasoning_content的预置工具调用；首两轮错误记录分别在`pdf_table_llm_ic1p0jg9`、`pdf_table_llm_mdmoztyg`，第二轮还定位到实验包装器工具绑定丢参数，均保留。
接口要求见[DeepSeek官方Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/)。实际成功调用证据在`pdf_table_llm_8wmwuw9x`及`pdf_table_llm_lnbfyrlo`，均位于系统临时目录。

- 单行数值：国家电力投资集团资产总计返回19551.01，与原表一致。
- 全页计数：模型实际调用续读区间[14,22)、[22,27)，最后输入可见[1,27)全部26个主体；正确计数15家，模型先输出3后改4，并输出两段JSON。保留原始JSONDecodeError和逐行覆盖审计，属于格式与统计失败，不能只说材料没召回。
- 缺失同期：模型返回answer=null并正确说明缺2024年同期；complete=true不符合原评分器的false预期，原判分保留。实验未充分定义complete含义，不能将此字段分歧等同于编造同比。

该轮证明模型可以使用临时表格并主动续读，但不保证金融统计准确；没有改提示词重跑直到通过，也没有降低原工具硬预算。
真实验证复现脚本为`table_loop_verify.py`及显式联网的`table_loop_llm.py`，后者默认新建临时目录并产生模型API用量。

补充字段关系核查：评级表Local原生matrix中，第一数据行的发行人和末列流动比率已缺失；正式TableBlock也缺这两项，表头未被标记。
PyMuPDF原生页面文字快照仍有“国家电力投资集团”和“0.85”，但按整表bbox排除正文后，正式TextBlock也没有主体名称。
因此问题同时包含本地表格抽取不完整和当前适配器的覆盖过滤缺少完整性检查，不能只笼统归因于36列或分块。
Docling对应行保留12列、主体及0.85；两页分别324/384单元格、12个显式表头。
目前模型视图仍是“表头列范围＋各行列范围/字符串值”，并未生成逐字段语义绑定、多级表头路径或字段级期间/单位。
此前真实统计失败使用的是Docling结果，最终输入含全部26主体行，不能归因于Local缺列。

## 旧链路退役

2026-12-07：先迁出新Local依赖的多栏排序和区域重叠算法，迁移阶段210项离线回归通过后清除旧PDF分块路径。
正式Local不再接收分块参数，Docling不再请求上游Chunk；旧分块配置与版本1邻接生成一并清除。
历史评估统计和冻结产物保留；旧在线探针显式报退役，不得将新解析结果冒充旧基线。仅诊断格式化留在实验目录，不参与正式建库。
本轮没有删除正式库、证据目录或哈希清单，没有重建、部署或调用真实模型。

清理后验收：建库、原始证据、配置、历史诊断、离线API和架构共294项通过；Ruff及21份Python文件的语法编译/Python3.10语法检查通过，diff空白检查通过。
完整tests另跑为675通过、3失败，失败均在本轮未修改的`mcp_rag_server.py`兼容入口：stdout含print、缺少main转发、stdio握手超时；当前该文件为已有PostgreSQL示例，不在本次清理中覆盖。
迁移初次验证遇到pytest默认临时目录权限和Conda输出编码故障，改用独立系统临时目录与UTF-8后重跑；清理中发现的废弃布尔配置测试参数和无用导入已同步修正。
上述离线检查不是新一轮真实PDF/LLM效果验收，历史最终验收成绩仍保持原样。
